import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import onnxruntime as ort
import scipy.interpolate

__all__ = ["WINDOW_SIZE", "Capacity", "CrepePredictor", "detect_voicing", "nccf_to_pov", "to_kaldi_pitch"]

Capacity = Literal["tiny", "small", "medium", "large", "full"]

# bin-number-to-cents mapping used by the CREPE classifier (360 pitch bins)
_CENTS_MAPPING = np.linspace(0, 7180, 360) + 1997.3794084376191
_SAMPLE_RATE = 16000
_TIMEOUT = 30
_REMOTE_URLS = {
    "tiny": "https://cognitive-ml.fr/downloads/crepe-predictor/v1/tiny.onnx",
    "small": "https://cognitive-ml.fr/downloads/crepe-predictor/v1/small.onnx",
    "medium": "https://cognitive-ml.fr/downloads/crepe-predictor/v1/medium.onnx",
    "large": "https://cognitive-ml.fr/downloads/crepe-predictor/v1/large.onnx",
    "full": "https://cognitive-ml.fr/downloads/crepe-predictor/v1/full.onnx",
}
_CHECKSUMS = {
    "tiny": "345b8ed787dc94236f237f234c6fb3f3f389291315b44909643c011b7a16f8c7",
    "small": "762e975d7717d5c47265344d3588dfac5bdee7e9a66d666a40f888a20eddbfa8",
    "medium": "00e25a2fbf0b141a2c739609fd1587cb8923daf78162d7dd3404413cc7fbf985",
    "large": "bff31dfecdaca02141cf3c1c3bc984e2ea2bef7de98d9cd6a36bbbe851fb12c4",
    "full": "9046c78f1cf40ebdbad1a2b3d9dc154dab36ef51ab55c6cd4d43776b9f5948ce",
}

WINDOW_SIZE = 1024  # samples per analysis window, fixed by the CREPE architecture


def _frame_view(audio: np.ndarray, hop_length: int, center: bool) -> np.ndarray:
    """Read-only view of ``audio`` as 1024-sample frames, one every ``hop_length`` samples."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError(f"audio must be a 1-D mono signal: got an array of shape {audio.shape}")
    if center:  # pad so frames are centered on their timestamps (first frame is zero-centered)
        audio = np.pad(audio, WINDOW_SIZE // 2)
    if len(audio) < WINDOW_SIZE:
        raise ValueError(f"audio is too short to form a single {WINDOW_SIZE}-sample frame: got {len(audio)} samples")
    return np.lib.stride_tricks.sliding_window_view(audio, WINDOW_SIZE)[::hop_length]


def _normalize(frames: np.ndarray) -> np.ndarray:
    """Copy of ``frames`` with each frame scaled to zero mean and unit variance, as CREPE expects."""
    frames = frames.copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames /= np.clip(frames.std(axis=1, keepdims=True), 1e-8, None)  # avoid /0 on constant (silent) frames
    return frames


def _local_average_cents(salience: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Weighted average of the cents mapping over a +/-4 bin window around each center."""
    salience = np.pad(salience, ((0, 0), (4, 4)))
    mapping = np.pad(_CENTS_MAPPING, (4, 4))
    index = centers[:, None] + np.arange(9)  # window [center-4, center+4] in padded coords
    window = np.take_along_axis(salience, index, axis=1)
    return (window * mapping[index]).sum(axis=1) / window.sum(axis=1)


def _viterbi(log_start: np.ndarray, log_trans: np.ndarray, log_emit: np.ndarray, max_jump: int) -> np.ndarray:
    """Generic Viterbi decode. ``log_emit`` has shape (n_frames, n_states)."""
    n_frames, n_states = log_emit.shape
    states = np.arange(n_states)
    sources = states + np.arange(-max_jump, max_jump + 1)[:, None]  # sources[k, j]: k-th candidate previous state of j
    in_range = (sources >= 0) & (sources < n_states)
    sources = np.clip(sources, 0, n_states - 1)
    band = np.where(in_range, log_trans[sources, states], -np.inf)
    score = log_start + log_emit[0]
    backpointers = np.empty((n_frames, n_states), dtype=np.min_scalar_type(n_states - 1))
    for t in range(1, n_frames):
        candidates = score[sources] + band
        best = candidates.argmax(axis=0)
        backpointers[t] = sources[best, states]
        score = candidates[best, states] + log_emit[t]
    path = np.empty(n_frames, dtype=int)
    path[-1] = score.argmax()
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = backpointers[t, path[t]]
    return path


def _viterbi_centers(salience: np.ndarray) -> np.ndarray:
    """Viterbi path over the 360 pitch bins with a transition prior enforcing continuity."""
    n, max_jump = 360, 11
    transition = np.maximum(max_jump + 1 - np.abs(np.subtract.outer(np.arange(n), np.arange(n))), 0.0)
    transition /= transition.sum(axis=1, keepdims=True)
    emission = np.eye(n) * 0.1 + 0.9 / n  # fixed self-probability, uniform otherwise
    observations = salience.argmax(axis=1)
    with np.errstate(divide="ignore"):
        return _viterbi(np.full(n, -np.log(n)), np.log(transition), np.log(emission)[:, observations].T, max_jump)


def _predict(
    session: ort.InferenceSession,
    audio: np.ndarray,
    viterbi: bool = True,
    center: bool = True,
    frame_shift: float = 0.01,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract the (POV, pitch) per frame."""
    hop_length = round(_SAMPLE_RATE * frame_shift)
    if hop_length < 1:
        raise ValueError(f"frame_shift must be at least one sample (1 / {_SAMPLE_RATE} s): got {frame_shift}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1: got {batch_size}")
    frames = _frame_view(audio, hop_length, center)
    name = session.get_inputs()[0].name
    salience = np.concatenate(  # activation matrix, (T, 360)
        [
            np.asarray(session.run(None, {name: _normalize(frames[start : start + batch_size])})[0])
            for start in range(0, len(frames), batch_size)
        ]
    )
    confidence = salience.max(axis=1)  # heuristic voicing probability
    centers = _viterbi_centers(salience) if viterbi else salience.argmax(axis=1)
    cents = _local_average_cents(salience, centers)
    frequency = 10 * 2 ** (cents / 1200)
    frequency[np.isnan(frequency)] = 0
    return np.stack([confidence, frequency], axis=1)


def detect_voicing(pov: np.ndarray) -> np.ndarray:
    """Decide which frames are voiced, from their probability of voicing.

    Decodes a two-state (unvoiced, voiced) HMM along a Viterbi path, with a strong prior on
    staying in the same state, so that isolated confident or unconfident frames do not flip it.
    This is the voicing decision :func:`to_kaldi_pitch` uses to choose the frames to interpolate.

    Args:
        pov: A 1-D array of probabilities of voicing in ``[0, 1]``, one per frame, e.g. the first
            column of the output of a :class:`CrepePredictor`.

    Returns:
        A 1-D integer array of the same length: 1 for voiced frames, 0 for unvoiced ones.

    Raises:
        ValueError: If ``pov`` is not 1-D, or if it is empty.
    """
    if pov.ndim != 1 or len(pov) == 0:
        raise ValueError(f"pov must be a non-empty 1-D array: got an array of shape {pov.shape}")
    means, variance = np.array([0.0, 1.0]), 0.25  # unvoiced and voiced states
    log_emit = -((pov[:, None] - means) ** 2) / (2 * variance)  # gaussian, up to a constant
    log_start = np.log([0.5, 0.5])
    log_trans = np.log([[0.99, 0.01], [0.01, 0.99]])  # prior on continuous voicing state
    return _viterbi(log_start, log_trans, log_emit, max_jump=1)


def nccf_to_pov(nccf: np.ndarray) -> np.ndarray:
    """Convert a normalized cross-correlation function (NCCF) into a probability of voicing.

    This is the mapping Kaldi's ``process-pitch`` applies (Ghahremani et al., ICASSP 2014).
    :func:`to_kaldi_pitch` inverts it to turn a probability of voicing back into an NCCF.

    Args:
        nccf: An array of NCCF values, typically in ``[0, 1]``, e.g. the first column of the
            output of Kaldi's ``compute-kaldi-pitch-feats``.

    Returns:
        An array of the same shape, of probabilities of voicing in ``(0, 1)``.
    """
    y = -5.2 + 5.4 * np.exp(7.5 * (nccf - 1)) + 4.8 * nccf - 2 * np.exp(-10 * nccf) + 4.2 * np.exp(20 * (nccf - 1))
    return 1 / (1 + np.exp(-y))


def _default_session_options() -> ort.SessionOptions:
    """Session options with one intra-op thread per available core."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        available_cores = os.process_cpu_count() or 1
    elif hasattr(os, "sched_getaffinity"):  # Linux
        available_cores = len(os.sched_getaffinity(0))
    else:
        available_cores = os.cpu_count() or 1

    options = ort.SessionOptions()
    options.intra_op_num_threads = available_cores
    return options


def _cache_dir() -> Path:
    """Cache directory for checkpoints."""
    base = os.environ.get("CREPE_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "crepe_predictor" / "checkpoints"


def _download(capacity: Capacity, destination: Path) -> None:
    """Download the reference ONNX checkpoint to ``destination``, checking its SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp_dir:
        tmp = Path(tmp_dir) / destination.name
        digest = hashlib.sha256()
        with urllib.request.urlopen(_REMOTE_URLS[capacity], timeout=_TIMEOUT) as response, tmp.open("wb") as f:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                f.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != _CHECKSUMS[capacity]:
            raise RuntimeError(
                f"checksum mismatch for the {capacity!r} checkpoint: "
                f"expected {_CHECKSUMS[capacity]}, got {digest.hexdigest()}"
            )
        tmp.replace(destination)


def _resolve_checkpoint(capacity: Capacity, checkpoint: str | Path | None) -> Path:
    """Resolve a checkpoint path, downloading and caching the remote one if needed."""
    if checkpoint is not None:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint at {path}")
        return path
    return CrepePredictor.download(capacity)


def to_kaldi_pitch(pitch: np.ndarray) -> np.ndarray:
    """Convert (POV, pitch) per frame into (NCCF, pitch) for Kaldi's ``process-pitch``.

    Unvoiced frames are detected with a voicing HMM and their pitch interpolated from the
    surrounding voiced frames, then the POV is converted back to an NCCF.

    Args:
        pitch: An ``(n_frames, 2)`` array of (POV, pitch), as returned by calling a
            :class:`CrepePredictor`: the probability of voicing in ``[0, 1]`` and the pitch in Hz.

    Returns:
        An ``(n_frames, 2)`` array of (NCCF, pitch): the NCCF in ``[0, 1]`` and the pitch in Hz,
        interpolated over unvoiced frames so that it is positive everywhere.

    Raises:
        ValueError: If ``pitch`` is empty, if no frame is voiced, or if the interpolated pitch is
            not positive everywhere.
    """
    to_remove = detect_voicing(pitch[:, 0]) == 0  # interpolate pitch values over the unvoiced frames
    if np.all(to_remove):
        raise ValueError("No voiced frames")
    data = pitch[:, 1].copy()
    keep = np.where(~to_remove)[0]
    first, last = keep[0], keep[-1]
    interp = scipy.interpolate.interp1d(keep, data[keep], fill_value="extrapolate")
    data[to_remove] = interp(np.where(to_remove)[0])
    data[:first] = data[first]
    data[last:] = data[last]
    if not np.all(data > 0):
        raise ValueError("Not all pitch values are positive after interpolation")
    grid = np.linspace(0, 1, 4096)
    nccf = np.interp(pitch[:, 0], nccf_to_pov(grid), grid, left=0.0, right=1.0)
    return np.stack([nccf, data], axis=1)


class CrepePredictor:
    def __init__(
        self,
        capacity: Capacity = "full",
        *,
        checkpoint: str | Path | None = None,
        providers: Sequence[str | tuple[str, dict[str, Any]]] | None = None,
        session_options: ort.SessionOptions | None = None,
    ) -> None:
        """CREPE for pitch inference.

        Resolve a checkpoint and open an ONNX Runtime session for it.

        Args:
            capacity: Model size, trading accuracy for speed. Ignored if ``checkpoint`` is given,
                except that it is still stored as ``self.capacity``.
            checkpoint: Path to a local ``.onnx`` file. If omitted, the checkpoint matching
                ``capacity`` is downloaded and cached under ``$CREPE_CACHE_DIR``,
                ``$XDG_CACHE_HOME``, or ``~/.cache/crepe_predictor/checkpoints``.
            providers: ONNX Runtime execution providers, in order of preference. Each is a
                provider name, or a ``(name, options)`` tuple to configure it, e.g.
                ``[("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]``.
                Defaults to ``["CPUExecutionProvider"]``.
            session_options: ONNX Runtime session options, e.g. to set the number of threads
                with ``intra_op_num_threads``, used as given. Defaults to ONNX Runtime's defaults,
                except for one intra-op thread per core this process may run on.

        Raises:
            FileNotFoundError: If ``checkpoint`` is given but does not exist.
            ValueError: If ``checkpoint`` is omitted and ``capacity`` is not a valid capacity.
            RuntimeError: If the downloaded checkpoint does not match its expected checksum.
            urllib.error.URLError: If the checkpoint must be downloaded and the download fails.
        """
        self.capacity = capacity
        path = _resolve_checkpoint(capacity, checkpoint)
        self.session = ort.InferenceSession(
            str(path),
            sess_options=_default_session_options() if session_options is None else session_options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )

    @classmethod
    def download(cls, capacity: Capacity) -> Path:
        """Download the checkpoint of a capacity into the cache, unless it is already there.

        Args:
            capacity: Model size: ``"tiny"``, ``"small"``, ``"medium"``, ``"large"``, or ``"full"``.

        Returns:
            The path of the checkpoint in the cache, under ``$CREPE_CACHE_DIR``,
            ``$XDG_CACHE_HOME``, or ``~/.cache/crepe_predictor/checkpoints``.

        Raises:
            ValueError: If ``capacity`` is not a valid capacity.
            RuntimeError: If the downloaded checkpoint does not match its expected checksum.
                Nothing is written to the cache then.
            urllib.error.URLError: If the download fails, e.g. without network access.
        """
        if capacity not in _CHECKSUMS:
            raise ValueError(f"invalid capacity {capacity!r}: choose in {', '.join(map(repr, _CHECKSUMS))}")
        path = _cache_dir() / f"{capacity}.onnx"
        if not path.is_file():
            _download(capacity, path)
        return path

    def __call__(
        self,
        audio: np.ndarray,
        *,
        viterbi: bool = True,
        center: bool = True,
        frame_shift: float = 0.01,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Estimate the pitch of a 16 kHz mono ``audio`` signal, frame by frame.

        Args:
            audio: 1-D array of mono audio samples at 16 kHz, typically float32 in ``[-1, 1]``.
                Each frame is normalized independently, so the overall scale does not matter.
            viterbi: If true, decode pitch bins along a Viterbi path that enforces pitch
                continuity across frames. Otherwise, take the most salient bin of each frame.
            center: If true, pad ``audio`` by half a window on both sides so that each frame
                is centered on its timestamp, the first one at time 0.
            frame_shift: Spacing between consecutive frames, in seconds. Rounded to a whole
                number of samples, which must be at least 1.
            batch_size: Maximum number of frames passed to the model at once. Peak memory grows
                with it but not with the length of ``audio``. The result does not depend on it,
                except for last-bit rounding when ONNX Runtime runs on several threads. Larger
                values can be faster on GPU. On CUDA it must stay below 8192 for the ``full``
                model (65536 for ``tiny``).

        Returns:
            An ``(n_frames, 2)`` array of (POV, pitch): the probability of voicing in ``[0, 1]``
            and the pitch in Hz. Pass it to :func:`to_kaldi_pitch` to get (NCCF, pitch) for Kaldi.

            There is one row per ``frame_shift``, as in the original CREPE. With
            ``hop_length = round(16000 * frame_shift)``, ``n_frames`` is
            ``1 + len(audio) // hop_length`` if ``center`` is true, and
            ``1 + (len(audio) - WINDOW_SIZE) // hop_length`` otherwise.

        Raises:
            ValueError: If ``audio`` is not 1-D, or too short to form a single frame (fewer than
                ``WINDOW_SIZE`` samples when ``center`` is false), or if ``frame_shift`` is
                shorter than one sample, or if ``batch_size`` is less than 1.
        """
        return _predict(self.session, audio, viterbi, center, frame_shift, batch_size)
