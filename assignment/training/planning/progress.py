"""Scene progress read from the camera frames: which boxes have left the table, how tall the tower is.

The cameras are fixed, and the reference subgoal frames show every box leaving its place on the table and
joining the tower. Each of those is a lasting change of a small image region. `SceneEvents` finds the
regions by comparing the episode's first frame with its last subgoal frame, orders them by the subgoal
frame at which they change, and then tells for any camera frame which of the changes it shows.

Only the episode's own frames are used: the first frame, the subgoal frames, and the current frame.
"""
import numpy as np

PICK, PLACE = 0, 1
CHROMA_BINS = 26


def chroma(x):
    x = np.asarray(x, np.float32)
    return x/(x.sum(-1, keepdims=True)+40.)


def chroma_bin(x):
    """Coarse chromaticity cell (red share, green share) of every pixel."""
    c = chroma(x)
    return (c[..., 0]*(CHROMA_BINS-1)).astype(int), (c[..., 1]*(CHROMA_BINS-1)).astype(int)


def color_gap(a, b):
    """Colour difference that mostly ignores shading: chromaticity, plus a little brightness."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return 255*np.abs(chroma(a)-chroma(b)).sum(-1)+.15*np.abs(a.mean(-1)-b.mean(-1))


def grow(mask, pixels):
    """The mask widened by `pixels` in the four directions."""
    for _ in range(pixels):
        wider = mask.copy()
        wider[..., 1:, :] |= mask[..., :-1, :]
        wider[..., :-1, :] |= mask[..., 1:, :]
        wider[..., :, 1:] |= mask[..., :, :-1]
        wider[..., :, :-1] |= mask[..., :, 1:]
        mask = wider
    return mask


def hand_mask(x, rim=2):
    """Pixels of the white hand (bright and unsaturated), widened by `rim` pixels to cover its shaded rim."""
    x = np.asarray(x, np.int16)
    return grow((x.max(-1)-x.min(-1) < 45) & (x.min(-1) > 145), rim)


class SceneEvents:
    """The lasting scene changes of one episode's reference, in the order the reference makes them.

    kinds[e]     PICK (a box leaves the table) or PLACE (a box joins the tower)
    times[e]     index of the first reference frame that shows the change (0 = the initial frame)
    owner        (H, W) event index of each pixel, -1 elsewhere
    ok           True when the reference shows the expected pick, place, pick, place, ... sequence
    pick_times, place_times, box, box_size, steps: the same per box; tower: the band the tower stands in
    """

    def __init__(self, init, goals, changed=50., agree=.8, min_pixels=20, gap=3, shown=.6, hidden=.3, spread=8):
        frames = np.concatenate([np.asarray(init)[None], np.asarray(goals)])
        count = len(frames)
        self.first, self.last = frames[0].astype(np.float32), frames[-1].astype(np.float32)
        self.shown, self.hidden = shown, hidden
        hand = hand_mask(frames)
        steady = ~hand[0] & ~hand[-1]
        differs = (color_gap(self.first, self.last) > changed) & steady
        like_last = color_gap(frames, self.last[None]) < color_gap(frames, self.first[None])
        valid = ~hand
        # Frame at which each pixel switches for good from its first look to its last look.
        before = ((~like_last) & valid).cumsum(0)
        after = (like_last & valid)[::-1].cumsum(0)[::-1]
        score = before[:-1]+after[1:]
        time = score.argmax(0)+1
        keep = differs & (score.max(0) >= agree*np.maximum(valid.sum(0), 1))
        # A box that left the table uncovers the background; a box on the tower covers it. The background's
        # colours are those of the pixels that look the same in the first and the last frame.
        same = steady & ~differs
        bins = lambda x: (x.astype(np.int32)//16*np.array([256, 16, 1])).sum(-1)  # noqa: E731
        common = np.bincount(np.concatenate([bins(frames[0])[same], bins(frames[-1])[same]]), minlength=4096)
        kind = np.where(common[bins(frames[-1])] >= common[bins(frames[0])], PICK, PLACE)
        # Events: pixels of one kind that switch around the same frame. Peaks of the switch-frame histogram
        # that are at least `gap` frames apart; every other pixel joins the nearest peak within gap-1 frames.
        found = []
        for k in (PICK, PLACE):
            mine = keep & (kind == k)
            hist = np.bincount(time[mine], minlength=count+1)
            peaks = []
            for t in np.argsort(-hist, kind='stable'):
                if hist[t] >= min_pixels and all(abs(t-p) >= gap for p in peaks):
                    peaks.append(int(t))
            for p in peaks:
                near = [t for t in range(count+1) if abs(t-p) < gap and min(peaks, key=lambda q: (abs(t-q), -hist[q])) == p]
                mask = mine & np.isin(time, near)
                # Dated the way a new frame will be measured: the frame after the last one that clearly lacks it.
                seen = mask[None] & valid
                known = seen.sum((1, 2)) >= hidden*mask.sum()
                show = (like_last & seen).sum((1, 2)) >= shown*np.maximum(seen.sum((1, 2)), 1)
                lacking = np.flatnonzero(known & ~show)
                start = int(lacking[-1])+1 if len(lacking) else int(np.argmax(known & show))
                if 0 < start < count:
                    found.append((start, k, mask))
        self.kinds, self.times, self.owner = [], [], np.full(time.shape, -1)
        for t, k, mask in sorted(found, key=lambda e: e[:2]):
            self.owner[mask] = len(self.kinds)
            self.kinds.append(k)
            self.times.append(t)
        self.size = np.bincount(self.owner[self.owner >= 0], minlength=len(self.kinds))
        boxes = len(self.kinds)//2
        self.ok = (boxes >= 1 and self.kinds == [PICK, PLACE]*boxes
                   and all(a < b for a, b in zip(self.times, self.times[1:])))
        # Per box, in the order the reference takes them: when it leaves the table and when it is on the tower.
        self.pick_times, self.place_times = self.times[0::2], self.times[1::2]
        self.box = np.where(self.owner % 2 == 0, self.owner//2, -1)  # (H, W) box whose place on the table this is
        self.box_size = self.size[0::2]
        # The tower can stand anywhere in the goal zone and be built in another order: look for the boxes' own
        # colours (those of the reference's finished tower) in a band around where the reference builds it.
        tower = (self.owner >= 0) & (self.owner % 2 == 1)
        self.tower = np.zeros_like(tower)
        half = tower.shape[1]//2
        for left in (0, half):
            ys, xs = np.nonzero(tower[:, left:left+half])
            if len(xs):
                (y0, y1), (x0, x1) = (np.percentile(v, (2, 98)).astype(int) for v in (ys, xs))
                self.tower[max(y0-spread, 0):y1+spread+1, left+max(x0-spread, 0):left+min(x1+spread+1, half)] = True
        self.tower &= self.box < 0
        self.palette = np.zeros((CHROMA_BINS, CHROMA_BINS), bool)
        if tower.any():
            hist = np.zeros((CHROMA_BINS, CHROMA_BINS))
            np.add.at(hist, tuple(chroma_bin(frames[-1][tower])), 1)
            for r, g in zip(*np.nonzero(hist >= .03*tower.sum())):
                self.palette[max(r-1, 0):r+2, max(g-1, 0):g+2] = True
        self.empty = self._fill(frames[0], hand[0])
        # How many box-coloured pixels each box adds to the tower in the reference: steps[j] for the j-th box.
        fills = [self._fill(f, h)-self.empty for f, h in zip(frames, hand)]
        ends = self.pick_times[1:]+[count]
        levels = [float(np.median(fills[b:max(e, b+1)])) for b, e in zip(self.place_times, ends)] if self.ok else []
        self.steps = np.diff([0.]+levels)
        self.ok = self.ok and bool((self.steps >= min_pixels).all())

    def _boxes(self, frame):
        """Box-coloured pixels in the tower band."""
        r, g = chroma_bin(frame)
        return self.tower & self.palette[r, g] & (frame.sum(-1) > 90)

    def _fill(self, frame, hand):
        return int((self._boxes(frame) & ~hand).sum())

    def observe(self, frame):
        """What a camera frame shows.

        gone   per box, the share of its visible table pixels that look empty (nan when the hand hides it)
        fill   number of box-coloured pixels in the tower band, beyond those of the first frame;
               in the reference, box j adds steps[j] of them when it joins the tower
        touch  number of hand pixels within 3 pixels of a box in the tower band: 0 once the hand has let go
               of the tower and moved off it
        """
        frame = np.asarray(frame)
        hand = hand_mask(frame)
        seen = (self.box >= 0) & ~hand
        like_last = color_gap(frame, self.last) < color_gap(frame, self.first)
        n = len(self.pick_times)
        visible = np.bincount(self.box[seen], minlength=n)
        empty = np.bincount(self.box[seen & like_last], minlength=n)
        gone = np.where(visible >= self.hidden*self.box_size, empty/np.maximum(visible, 1), np.nan)
        boxes = self._boxes(frame)
        touch = int((grow(boxes, 3) & hand_mask(frame, 0)).sum())
        return gone, int((boxes & ~hand).sum())-self.empty, touch
