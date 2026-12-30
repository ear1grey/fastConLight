"""Follow a Philips TV's Ambilight with colour lights.

The TV's colours are read through Home Assistant's Philips TV integration
(philips_js), so there is nothing extra to pair. Lights follow while one of
AMBILIGHT_EFFECTS is their effect.

No Home Assistant imports, so all of it can be unit tested on its own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
import logging
import math
import time
from typing import Protocol

from .protocol import light_rgb

_LOGGER = logging.getLogger(__name__)

SIDES = ("left", "top", "right", "bottom")
# Effect name -> TV sides whose colours it follows
AMBILIGHT_EFFECTS: dict[str, tuple[str, ...]] = {
    "Ambilight": SIDES,
    "Ambilight left": ("left",),
    "Ambilight top": ("top",),
    "Ambilight right": ("right",),
    "Ambilight bottom": ("bottom",),
}
# Response setting -> time constant of the smoothing in seconds
RESPONSES = {"fast": 0.0, "balanced": 0.35, "calm": 1.2}
DEFAULT_RESPONSE = "balanced"

POLL_INTERVAL = 0.25  # seconds between reads while the TV shows a picture
IDLE_INTERVAL = 5.0  # the same while it doesn't
READ_TIMEOUT = 2.0
# Short read errors keep the last colour; after this the lights go back to
# the colour or white they had before
LOST_AFTER = 5.0
# Time on air per update. Longer ones once the colour stands still and now and
# then after, so a light that missed an update catches up
STREAM_DURATION = 0.15
SETTLE_AFTER = 0.8
SETTLE_DURATION = 0.6
REFRESH_INTERVAL = 15.0

MIN_LEVEL = 5
BLACK = 8  # below this (0-255) the picture counts as black
# Smaller changes than these aren't visible and aren't sent
COLOR_STEP = 6
LEVEL_STEP = 3

type Color = tuple[float, float, float]
type Reader = Callable[[], Awaitable[dict | None]]


class Device(Protocol):
    """The part of FastconDevice used here."""

    did: str
    group: int


def _channel(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"not a colour value: {value!r}")
    return min(255.0, max(0.0, float(value)))


def side_color(frame: dict, sides: Iterable[str]) -> Color | None:
    """Colour of the given sides of an Ambilight frame, None if it has none.

    Frame: layer -> side -> pixel number -> {"r", "g", "b"}. Vivid pixels count
    more for the hue, as a plain mean of different colours turns grey; the
    brightness is the mean over all pixels. A TV without lights on the wanted
    sides (many have none at the bottom) gives the colour of all it has.
    """
    pixels: dict[str, list[Color]] = {side: [] for side in SIDES}
    for layer in frame.values() if isinstance(frame, dict) else ():
        if not isinstance(layer, dict):
            continue
        for side in SIDES:
            if not isinstance(leds := layer.get(side), dict):
                continue
            for led in leds.values():
                try:
                    pixels[side].append(tuple(_channel(led[c]) for c in "rgb"))
                except (KeyError, TypeError, ValueError):
                    continue
    chosen = [p for side in sides for p in pixels[side]] or [
        p for side in SIDES for p in pixels[side]
    ]
    if not chosen:
        return None
    weights = [max(p) - min(p) + 0.05 * max(p) for p in chosen]
    brightness = sum(max(p) for p in chosen) / len(chosen)
    if not (total := sum(weights)):
        return 0.0, 0.0, 0.0
    mean = [sum(w * p[i] for w, p in zip(weights, chosen)) / total for i in range(3)]
    scale = brightness / max(mean)
    return mean[0] * scale, mean[1] * scale, mean[2] * scale


def smooth(old: Color | None, new: Color, elapsed: float, constant: float) -> Color:
    """Exponential smoothing, independent of how often frames arrive."""
    if old is None or constant <= 0:
        return new
    share = 1 - math.exp(-elapsed / constant)
    return tuple(o + (n - o) * share for o, n in zip(old, new))


def differs(command: bytes, last: bytes) -> bool:
    """Whether a colour command is visibly different from the last one."""
    if len(command) != len(last):
        return True
    return abs((command[0] & 0x7F) - (last[0] & 0x7F)) >= LEVEL_STEP or any(
        abs(a - b) >= COLOR_STEP for a, b in zip(command[1:4], last[1:4])
    )


@dataclass
class _Followed:
    device: Device
    effect: str
    level: int  # brightest it may get, 5-127
    fallback: bytes  # command for its own colour, while the TV shows nothing
    fallback_sent: bool = False


@dataclass
class _Sent:
    command: bytes
    changed: float
    aired: float
    settled: bool = False


@dataclass(frozen=True)
class Target:
    """Who one update goes to: a light, a whole group, or all lights."""

    dids: frozenset[str]
    group: int | None = None  # group id; 0 = every light of the mesh


class AmbilightFollower:
    """Turns the TV's colours into light commands."""

    def __init__(
        self,
        read: Reader,
        send: Callable[[Target, bytes, float], None],
        send_once: Callable[[Target, bytes], None],
        lights: Callable[[], Iterable[Device]],
        response: str = DEFAULT_RESPONSE,
    ) -> None:
        self._read = read
        self._send = send
        self._send_once = send_once
        self._lights = lights
        self._constant = RESPONSES.get(response, RESPONSES[DEFAULT_RESPONSE])
        self._followed: dict[str, _Followed] = {}
        self._changed = asyncio.Event()
        self._smoothed: dict[str, Color] = {}
        self._hue: dict[str, Color] = {}
        self._sent: dict[Target, _Sent] = {}
        self._last_frame: float | None = None
        self._failing = False
        self.frames = 0
        self.updates = 0

    def follow(
        self,
        devices: Iterable[Device],
        effect: str,
        level: int,
        fallback: bytes,
        restored: bool = False,
    ) -> None:
        """Let lights follow; `restored` ones keep what they show until the TV is on."""
        for device in devices:
            self._followed[device.did] = _Followed(device, effect, level, fallback, restored)
        self._sent.clear()
        self._changed.set()

    def release(self, dids: Iterable[str]) -> None:
        """Stop following, e.g. because the light got another command."""
        for did in dids:
            if self._followed.pop(did, None) is not None:
                self._sent.clear()

    def following(self, did: str) -> bool:
        """Whether a light follows the TV."""
        return did in self._followed

    def status(self) -> dict:
        """For the diagnostics download."""
        return {
            "following": len(self._followed),
            "frames": self.frames,
            "updates": self.updates,
            "last_frame_age": (
                None if self._last_frame is None else round(time.monotonic() - self._last_frame, 1)
            ),
        }

    async def run(self) -> None:
        """Read and send until cancelled; does nothing while no light follows."""
        while True:
            self._changed.clear()
            if not self._followed:
                self._smoothed.clear()
                self._last_frame = None
                await self._changed.wait()
                continue
            started = time.monotonic()
            shown = False
            try:
                shown = self.process(await self._async_frame(), time.monotonic())
            except Exception:  # noqa: BLE001 - one bad frame must not end following
                _LOGGER.exception("Could not follow the Ambilight")
            wait = POLL_INTERVAL - (time.monotonic() - started) if shown else IDLE_INTERVAL
            if self._last_frame is not None and not shown:
                wait = 1.0  # a short dropout
            try:
                await asyncio.wait_for(self._changed.wait(), max(wait, 0.02))
            except TimeoutError:
                pass

    async def _async_frame(self) -> dict | None:
        try:
            async with asyncio.timeout(READ_TIMEOUT):
                frame = await self._read()
        except Exception as err:  # noqa: BLE001 - whatever the TV's library raises
            if not self._failing:
                _LOGGER.warning("Could not read the TV's Ambilight colours: %r", err)
            self._failing = True
            return None
        self._failing = False
        return frame

    def process(self, frame: dict | None, now: float) -> bool:
        """Send what a frame changes; returns whether it held a picture."""
        colors = {
            effect: side_color(frame, AMBILIGHT_EFFECTS[effect])
            for effect in ({f.effect for f in self._followed.values()} if frame else ())
        }
        if not colors or None in colors.values():
            if self._last_frame is None or now - self._last_frame > LOST_AFTER:
                self._last_frame = None
                self._fall_back()
            return False
        elapsed = 0.0 if self._last_frame is None else now - self._last_frame
        self._last_frame = now
        self.frames += 1
        for effect, color in colors.items():
            self._smoothed[effect] = smooth(
                self._smoothed.get(effect), color, elapsed, self._constant
            )
        for followed in self._followed.values():
            followed.fallback_sent = False
        targets = self._targets(lambda f: (f.effect, f.level))
        self._sent = {t: s for t, s in self._sent.items() if t in targets}
        for target, (effect, level) in targets.items():
            self._update(target, self._command(effect, level), now)
        return True

    def _fall_back(self) -> None:
        """Give lights their own colour while the TV shows nothing."""
        self._smoothed.clear()
        self._sent.clear()
        waiting = {did for did, f in self._followed.items() if not f.fallback_sent}
        if not waiting:
            return
        for target, command in self._targets(lambda f: f.fallback, waiting).items():
            self._send_once(target, command)
        for did in waiting:
            self._followed[did].fallback_sent = True

    def _command(self, effect: str, level: int) -> bytes:
        color = self._smoothed[effect]
        value = max(color)
        if value >= BLACK:
            self._hue[effect] = tuple(c * 255 / value for c in color)
        # In black scenes the light dims but keeps its hue instead of going off
        r, g, b = self._hue.get(effect, (255.0, 255.0, 255.0))
        return light_rgb(
            round(r), round(g), round(b), max(MIN_LEVEL, min(level, round(level * value / 255)))
        )

    def _update(self, target: Target, command: bytes, now: float) -> None:
        last = self._sent.get(target)
        if last is None or differs(command, last.command):
            self._sent[target] = _Sent(command, now, now)
            duration = STREAM_DURATION
        elif not last.settled and now - last.changed >= SETTLE_AFTER:
            last.settled = True
            last.command, last.aired = command, now
            duration = SETTLE_DURATION
        elif last.settled and now - last.aired >= REFRESH_INTERVAL:
            last.aired = now
            command, duration = last.command, SETTLE_DURATION
        else:
            return
        self.updates += 1
        self._send(target, command, duration)

    def _targets[T](
        self, wanted: Callable[[_Followed], T], only: set[str] | None = None
    ) -> dict[Target, T]:
        """As few targets as possible: all lights, else whole groups, else single lights.

        A group command reaches every light in the group, so it is only used if
        they all follow the same way.
        """
        want = {
            did: wanted(f) for did, f in self._followed.items() if only is None or did in only
        }
        lights = list(self._lights())
        everyone = {light.did for light in lights}
        if len(everyone) > 1 and everyone == want.keys() and len(set(want.values())) == 1:
            return {Target(frozenset(everyone), 0): next(iter(want.values()))}
        targets: dict[Target, T] = {}
        for group in sorted({light.group for light in lights if light.group}):
            members = {light.did for light in lights if light.group == group}
            if (
                len(members) > 1
                and members <= want.keys()
                and len({want[did] for did in members}) == 1
            ):
                targets[Target(frozenset(members), group)] = want[next(iter(members))]
                want = {did: value for did, value in want.items() if did not in members}
        targets.update({Target(frozenset((did,))): value for did, value in want.items()})
        return targets
