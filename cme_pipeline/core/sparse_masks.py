"""Lossless nonempty-frame Boolean mask storage for continuous runs."""
import numpy as np


class SparseFrameMask:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.dtype = np.dtype(bool)
        self.frames = {}

    def __getitem__(self, i):
        if not isinstance(i, (int, np.integer)):
            raise TypeError("SparseFrameMask supports integer frame indexing")
        if i < 0:
            i += self.shape[0]
        if not 0 <= i < self.shape[0]:
            raise IndexError(i)
        return self.frames[i] if i in self.frames else np.zeros(self.shape[1:], dtype=bool)

    def __setitem__(self, i, mask):
        mask = np.asarray(mask)
        if not 0 <= i < self.shape[0] or mask.shape != self.shape[1:] or mask.dtype != self.dtype:
            raise ValueError("Invalid sparse mask frame")
        if mask.any():
            self.frames[int(i)] = mask.copy()
        else:
            self.frames.pop(int(i), None)

    def active_items(self):
        for i in sorted(self.frames):
            yield i, self.frames[i]

    def sum(self):
        return sum(int(mask.sum()) for mask in self.frames.values())

    @classmethod
    def from_dense(cls, masks):
        if masks.ndim != 3 or masks.dtype != np.bool_:
            raise ValueError("Expected Boolean 3D masks")
        result = cls(masks.shape)
        for i in np.flatnonzero(masks.any(axis=(1, 2))):
            result[int(i)] = masks[i]
        return result


def active_items(mask):
    if isinstance(mask, SparseFrameMask):
        yield from mask.active_items()
    else:
        for i in np.flatnonzero(mask.any(axis=(1, 2))):
            yield int(i), mask[i]


def masks_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ai = dict(active_items(a))
    bi = dict(active_items(b))
    return ai.keys() == bi.keys() and all(np.array_equal(ai[i], bi[i]) for i in ai)


def save_sparse_masks(path, masks):
    # Explicit version marker; never interpret legacy dense data as sparse.
    arrays = {"__sparse_frame_mask_v1__": np.array(1, dtype=np.int64)}
    for key, mask in masks.items():
        items = list(active_items(mask))
        arrays[key + "__shape"] = np.array(mask.shape, dtype=np.int64)
        arrays[key + "__indices"] = np.array([i for i, _ in items], dtype=np.int64)
        arrays[key + "__frames"] = (np.stack([m for _, m in items]) if items
                                     else np.empty((0, *mask.shape[1:]), dtype=bool))
    np.savez_compressed(path, **arrays)


def load_family_masks(path):
    """Read legacy dense NPZ or versioned sparse NPZ without pickle."""
    with np.load(path, allow_pickle=False) as saved:
        marker = "__sparse_frame_mask_v1__"
        if marker not in saved.files:
            return {key: saved[key] for key in saved.files}
        if saved[marker].shape != () or saved[marker].item() != 1:
            raise ValueError("Unsupported sparse mask version")
        keys = [key[:-7] for key in saved.files if key.endswith("__shape")]
        expected = {marker} | {key + suffix for key in keys
                              for suffix in ("__shape", "__indices", "__frames")}
        if set(saved.files) != expected:
            raise ValueError("Invalid sparse archive keys")
        result = {}
        for key in keys:
            shape, idx, frames = (saved[key + suffix] for suffix in
                                  ("__shape", "__indices", "__frames"))
            if (shape.shape != (3,) or shape.dtype.kind not in "iu"
                    or np.any(shape < 0) or idx.ndim != 1 or idx.dtype.kind not in "iu"
                    or frames.dtype != np.bool_
                    or frames.shape != (len(idx), *shape[1:])
                    or np.any(idx < 0) or np.any(idx >= shape[0])
                    or np.any(idx[1:] <= idx[:-1])
                    or not frames.any(axis=(1, 2)).all()):
                raise ValueError("Invalid sparse mask payload: " + key)
            mask = SparseFrameMask(shape)
            for i, frame in zip(idx, frames):
                mask[int(i)] = frame
            result[key] = mask
        return result
