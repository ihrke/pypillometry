from collections.abc import Iterator, Mapping, MutableMapping
import warnings

import numpy as np
from typing import Optional, Dict, List, Union, Tuple
from numpy.typing import NDArray
from loguru import logger
from ..convenience import ByteSize, _round_values
from ..state import Stateful


def _check_eye_name(eye: str) -> None:
    """Raise a ValueError if `eye` cannot be used as an eye name.

    Keys are ``"<eye>_<variable>"`` and the variable is everything after the
    first ``_``, so eye names may not contain ``_``.
    """
    if not isinstance(eye, str) or eye == "" or "_" in eye:
        raise ValueError(
            f"Invalid eye name {eye!r}: eye names must be non-empty and may not "
            "contain '_' (keys are '<eye>_<variable>' and the variable is "
            "everything after the first '_')")


def _join_key(key: Tuple[str, str]) -> str:
    """Join an ``(eye, variable)`` tuple to a key, checking the eye name."""
    if len(key) != 2:
        raise ValueError("Tuple key must have exactly 2 elements (eye, variable)")
    _check_eye_name(key[0])
    return "_".join(key)


#: dtype of the layer bit-fields (one bit per layer)
LAYER_DTYPE = np.uint16
#: maximum number of layers (bits of `LAYER_DTYPE`)
MAX_LAYERS = 16


#: the standard layers: missing data (blink, offscreen, divergence, user),
#: reconstructed data (interpolated) and periods outside the analysis (excluded)
STANDARD_LAYERS = ("blink", "partial_blink", "transient", "island", "interpolated",
                   "offscreen", "divergence", "user", "excluded")
#: layers stored in `EyeDataDict.rec_layers` (recording-wide)
REC_LAYERS = ("excluded",)
#: stands for all layers in a policy (except internal ones, whose names
#: start with "_")
ALL_LAYERS = "*"


class MaskPolicy:
    """
    Which samples count as unusable (masked).

    A sample is masked if its value is NaN (with `nan`), or if one of the
    `layers` is set and none of the layers in `unless` is set. Recording-wide
    layers (e.g., ``"excluded"``) mask a sample regardless of `unless`.

    The predefined policies are in `POLICIES`: ``"default"`` (NaN and all
    layers are masked: blinks, off-screen gaze, eye divergences, user
    masks, excluded periods and the layers of
    :meth:`~pypillometry.EyeData.mask_signal` or your own; interpolated
    samples are used), ``"strict"`` (interpolated samples are masked too)
    and ``"raw"`` (nothing is masked, not even NaN). All processing and
    analysis methods take the policy as their `policy` argument.

    Parameters
    ----------
    layers : str or list of str
        layers that make a sample unusable; ``"*"`` stands for all layers
        (except internal ones, whose names start with ``_``)
    unless : str or list of str
        layers that make a sample usable again (e.g., ``"interpolated"``:
        the value was reconstructed)
    nan : bool
        NaN values are unusable
    name : str, optional
        name of the policy
    exclude : str or list of str
        layers that do not make a sample unusable, even with ``"*"``

    Examples
    --------
    >>> d.mask("left", "pupil", policy=MaskPolicy(["blink"]))  # doctest: +SKIP
    """

    def __init__(self, layers=(), unless=(), nan: bool = True, name: Optional[str] = None,
                 exclude=()) -> None:
        self.layers = (layers,) if isinstance(layers, str) else tuple(layers)
        self.unless = (unless,) if isinstance(unless, str) else tuple(unless)
        self.nan = bool(nan)
        self.name = name
        self.exclude = (exclude,) if isinstance(exclude, str) else tuple(exclude)

    def __repr__(self) -> str:
        return (f"MaskPolicy(layers={list(self.layers)}, unless={list(self.unless)}, "
                f"nan={self.nan}"
                + (f", exclude={list(self.exclude)}" if self.exclude else "")
                + (f", name={self.name!r})" if self.name else ")"))


#: predefined policies (see :class:`MaskPolicy`): all layers are missing
#: data except "interpolated" (the value was reconstructed)
POLICIES = {
    "default": MaskPolicy(ALL_LAYERS, unless="interpolated", name="default"),
    "strict": MaskPolicy(ALL_LAYERS, name="strict"),
    "raw": MaskPolicy(nan=False, name="raw"),
}


def _as_policy(policy) -> MaskPolicy:
    """MaskPolicy from a policy, the name of a predefined one or a list of layers."""
    if isinstance(policy, MaskPolicy):
        return policy
    if isinstance(policy, str):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; predefined policies: "
                             f"{', '.join(POLICIES)} (or a MaskPolicy or a list of layers)")
        return POLICIES[policy]
    return MaskPolicy(policy)


def _without_layer(policy, name: str) -> MaskPolicy:
    """`policy` without the layer `name` (e.g., the layer that a detector is
    about to replace)."""
    policy = _as_policy(policy)
    return MaskPolicy([n for n in policy.layers if n != name], policy.unless, policy.nan,
                      exclude=policy.exclude + (name,))


def _layer_bits(layer_names, names) -> int:
    """Bit mask of the layers `names` in the registry `layer_names` (layer i
    is bit i; 0 for layers that are not registered)."""
    if isinstance(names, str):
        names = [names]
    return sum(1 << layer_names.index(n) for n in dict.fromkeys(names) if n in layer_names)


def _masking_bits(layer_names, policy) -> int:
    """Bit mask of the layers that make a sample unusable under `policy`
    (``"*"`` resolved to the layers in `layer_names`, without `exclude`)."""
    policy = _as_policy(policy)
    names = [n for n in policy.layers if n != ALL_LAYERS]
    if ALL_LAYERS in policy.layers:
        names += [n for n in layer_names if not n.startswith("_")]
    return _layer_bits(layer_names, [n for n in names if n not in policy.exclude])


def _policy_mask(layers, layer_names, policy="default", values=None,
                 rec_layers=None) -> NDArray:
    """
    Boolean mask (True: unusable sample) of the layer bit-fields `layers`
    (registry `layer_names`) under `policy` (see :class:`MaskPolicy`);
    `values` are masked where they are NaN (if the policy says so) and the
    recording-wide layers `rec_layers` mask regardless of `unless`.

    Raises
    ------
    ValueError
        if the policy names a layer that is neither a standard layer nor
        in `layer_names`
    """
    policy = _as_policy(policy)
    unknown = [name for name in policy.layers + policy.unless
               if name not in STANDARD_LAYERS and name not in layer_names
               and name != ALL_LAYERS
               and not name.startswith("_")]  # internal layers
    if unknown:
        raise ValueError(f"unknown layer(s) {', '.join(unknown)}; registered layers: "
                         f"{', '.join(layer_names) or 'none'}")
    bits = _masking_bits(layer_names, policy)
    masked = (layers & bits) != 0
    unless = _layer_bits(layer_names, policy.unless)
    if unless:
        masked &= (layers & unless) == 0
    # recording-wide layers (e.g., excluded): `unless` does not apply
    if rec_layers is not None:
        masked |= (rec_layers & bits) != 0
    if policy.nan and values is not None:
        masked |= np.isnan(values)
    return masked


class _PolicyMask(Mapping):
    """
    Read-only mapping key -> int mask (1: masked) of an :class:`EyeDataDict`
    under the default mask policy (see `POLICIES`).

    The arrays are computed on access and are read-only; change masks with
    the methods of :class:`EyeDataDict` (e.g., `set_mask`, `add_mask`).
    """

    def __init__(self, d) -> None:
        self._d = d

    def __getitem__(self, key) -> NDArray:
        out = self._d.get_policy_mask(key).astype(int)
        out.flags.writeable = False
        return out

    def __iter__(self) -> Iterator[str]:
        return iter(self._d.data)

    def __len__(self) -> int:
        return len(self._d.data)

    def __contains__(self, key) -> bool:
        return key in self._d.data


def _decimate_layers(layers, factor) -> NDArray:
    """Decimated layer bit-field: a bit is set where it is set for more than
    half of the samples in the window (the last window may be shorter)."""
    n = len(layers)
    nw = -(-n // factor)
    out = np.zeros(nw, dtype=LAYER_DTYPE)
    if n == 0:
        return out
    windows = np.concatenate([layers, np.zeros(nw * factor - n, dtype=LAYER_DTYPE)])
    windows = windows.reshape(nw, factor)
    size = np.full(nw, factor)
    size[-1] = n - (nw - 1) * factor
    present = int(np.bitwise_or.reduce(layers))
    for i in range(present.bit_length()):
        bit = LAYER_DTYPE(1 << i)
        if present & bit:
            out[2 * ((windows & bit) != 0).sum(axis=1) > size] |= bit
    return out


class EyeDataDict(MutableMapping, Stateful):
    """
    A dictionary that contains 1-dimensional ndarrays of equal length
    and with the same datatype (float).
    Drops empty entries (None or length-0 ndarrays).

    Keys stored in this dictionary have the following shape:
    (eye)_(variable) where eye can be any string identifier (e.g., "left", "right", 
    "mean", "median", "regress", or any other custom identifier) and variable is any 
    string identifier (e.g., "x", "y", "pupil", "baseline", "response", or any other 
    custom identifier).

    Values are stored as given (converted to float); NaN values are masked.
    No other values are treated as missing (e.g., a pupil size of 0 is kept);
    converting missing-value codes to NaN is up to the code that reads the data.

    Each key also has mask *layers*: a bit-field (`layers`, dtype
    `LAYER_DTYPE`) with one bit per named layer (e.g., ``"blink"``). The
    layer names are registered in `layer_names` (the same for all keys);
    a layer gets the next free bit when it is first set. Layers that
    apply to all keys (e.g., ``"excluded"``) are stored once, in
    `rec_layers` (recording-wide layers, same registry). `mask` is the
    mask under the default mask policy as one 0/1 array per key (see
    :class:`MaskPolicy`).

    The dictionary can be indexed by a string "eye_variable" or by a tuple
    ("eye", "variable") like data["left","x"] or data["left_x"].
    """

    # state (see pypillometry.state): data, masks and layers
    _STATE_FIELDS = (("values", None, "data"), "layers", "layer_names", "rec_layers")
    _STATE_EXCLUDE = ("length", "shape")

    def __init__(self, *args, **kwargs) -> None:
        self.data: Dict[str, NDArray] = dict()
        self.layers: Dict[str, NDArray] = dict()  # layer bit-fields
        self.layer_names: List[str] = []  # layer i is bit 1 << i
        # recording-wide layers (one bit-field for all keys; None without data)
        self.rec_layers: Optional[NDArray] = None
        self.length: int = 0
        self.shape: Optional[Tuple[int, ...]] = None
        self.update(dict(*args, **kwargs))  # use the free update to set keys

    def get_available_eyes(self, variable=None) -> list[str]:
        """
        Return a list of available eyes.
        
        Parameters
        ----------
        variable : str, optional
            If specified, return only eyes for this variable.

        Returns
        -------
        list of str
            names of the available eyes (e.g., ``["left", "right"]``), in the
            order in which they were added
        """
        if variable is not None:
            eyes=[k.split("_")[0] for k in self.data.keys() if k.partition("_")[2] == variable]
        else:
            eyes=[k.split("_")[0] for k in self.data.keys()]
        return list(dict.fromkeys(eyes))

    def get_available_variables(self) -> list[str]:
        """
        Return a list of available variables.

        Returns
        -------
        list of str
            names of the available variables (e.g., ``["x", "y", "pupil"]``),
            in the order in which they were added
        """
        variables = []
        for k in self.data.keys():
            parts = k.split("_", 1)  # Split only on first underscore
            if len(parts) > 1:
                variables.append(parts[1])
        return list(dict.fromkeys(variables))

    def get_eye(self, eye: str) -> 'EyeDataDict':
        """
        Return a subset EyeDataDict with all variables for a given eye.
        
        Parameters
        ----------
        eye : str
            The eye to get data for ('left', 'right', 'mean', etc.)
        
        Returns
        -------
        EyeDataDict
            A new EyeDataDict containing only data for the specified eye
            (copies, with their masks and layers)
        
        Examples
        --------
        >>> d = EyeDataDict(left_x=[1,2], left_y=[3,4], right_x=[5,6])
        >>> left_data = d.get_eye('left')
        >>> print(left_data.data.keys())
        dict_keys(['left_x', 'left_y'])
        """
        return self._subset([k for k in self.data if k.startswith(eye+"_")])
    
    def get_variable(self, variable) -> 'EyeDataDict':
        """
        Return a subset EyeDataDict with all eyes for a given variable.

        Parameters
        ----------
        variable : str
            The variable to get data for ('x', 'y', 'pupil', etc.)

        Returns
        -------
        EyeDataDict
            A new EyeDataDict containing only data for the specified variable
            (copies, with their masks and layers)
        """
        return self._subset([k for k in self.data if k.partition("_")[2] == variable])

    def _subset(self, keys) -> 'EyeDataDict':
        """Copy of the channels `keys` with their layers (and the
        recording-wide layers)."""
        new_dict = EyeDataDict()
        new_dict.layer_names = list(self.layer_names)
        for key in keys:
            new_dict._set_channel(key, self.data[key].copy(), self.layers[key])
        if keys and self.rec_layers is not None:
            new_dict.rec_layers = self.rec_layers.copy()
        return new_dict

    def select(self, eyes=None, variables=None) -> List[Tuple[str, str]]:
        """
        Return the existing (eye, variable) pairs for the given eyes and variables.

        Only pairs for which data is stored are returned, so data where not
        every eye has every variable (e.g., ``left_pupil``, ``left_x``,
        ``right_pupil``) can be processed pair by pair.

        Parameters
        ----------
        eyes : str or list of str, optional
            eye(s) to select; if None or empty, all available eyes
        variables : str or list of str, optional
            variable(s) to select; if None or empty, all available variables

        Returns
        -------
        list of tuple
            ``(eye, variable)`` pairs, ordered by eye, then variable (in the
            order given or, for all eyes/variables, the order of the data)

        Raises
        ------
        KeyError
            if something that was explicitly requested does not exist: a
            pair (if both `eyes` and `variables` are given), or an eye or
            variable without any data among the selected pairs (if only
            one of them is given). The message lists the available channels.
        ValueError
            if a requested eye name contains ``_`` (eye names may not
            contain ``_``, see :meth:`_validate_key`)

        Examples
        --------
        >>> d = EyeDataDict(left_pupil=[1,2], left_x=[3,4], right_pupil=[5,6])
        >>> d.select()
        [('left', 'pupil'), ('left', 'x'), ('right', 'pupil')]
        >>> d.select(variables="x")
        [('left', 'x')]
        """
        pairs = self._select(eyes, variables)
        # name the channels in the log of the calling method
        logger.opt(depth=1).debug("channels: %s" % ", ".join(f"{e}_{v}" for e, v in pairs))
        return pairs

    def _select(self, eyes=None, variables=None) -> List[Tuple[str, str]]:
        """:meth:`select` without the debug log."""
        eyes_given = eyes is not None and len(eyes) > 0
        vars_given = variables is not None and len(variables) > 0
        eyes = ([eyes] if isinstance(eyes, str) else list(eyes)) if eyes_given else self.eyes
        variables = (([variables] if isinstance(variables, str) else list(variables))
                     if vars_given else self.variables)

        pairs = [(e, v) for e in eyes for v in variables if f"{e}_{v}" in self.data]
        if eyes_given:
            for eye in eyes:
                _check_eye_name(eye)
        if eyes_given and vars_given:
            missing = [f"{e}_{v}" for e in eyes for v in variables if (e, v) not in pairs]
        elif eyes_given:
            missing = [e for e in eyes if not any(pe == e for pe, _ in pairs)]
        elif vars_given:
            missing = [v for v in variables if not any(pv == v for _, pv in pairs)]
        else:
            missing = []
        if missing:
            raise KeyError("No data for %s; available channels: %s"
                           % (", ".join(missing), ", ".join(self.data.keys())))
        return pairs

    def __contains__(self, key) -> bool:
        return key in self.data

    def __getitem__(self, key) -> NDArray:
        if isinstance(key, tuple):
            key = _join_key(key)
        return self.data[key]

    def __setitem__(self, key: str | tuple[str, str], value: NDArray) -> None:
        if value is None or len(value) == 0:
            return
        # the mask of a masked array is kept (``"user"`` layer)
        mask = np.ma.getmaskarray(value) if isinstance(value, np.ma.MaskedArray) else None
        value = np.array(np.ma.getdata(value)).astype(float)
        if self.length > 0 and self.shape is not None:
            if value.shape != self.shape:
                raise ValueError(
                    f"Array must have shape {self.shape}, got {value.shape}"
                )
        if self.length==0 or self.shape is None:
            self.length=value.shape[0]
            self.shape=value.shape
        if np.any(np.array(self.shape)!=np.array(value.shape)):
            raise ValueError("Array must have same dimensions as existing arrays")
        key = self._validate_key(key)  # Only validate key when setting values

        self.data[key] = value
        self.layers[key] = np.zeros(self.shape, dtype=LAYER_DTYPE)  # NaN: from the values
        self._init_rec_layers()
        if mask is not None and mask.any():
            self.set_mask(key, mask)

    def set_with_mask(self, key: Union[str, Tuple[str, str]], value: NDArray, 
                      mask: Optional[NDArray] = None, preserve_mask: bool = False) -> None:
        """
        Set data array with explicit mask control.
        
        This method provides more control over mask handling than __setitem__,
        which always resets the mask to zeros (except for NaN values) and
        clears the layers.
        
        Parameters
        ----------
        key : str or tuple
            Dictionary key for the data (e.g., "left_pupil" or ("left", "pupil"))
        value : NDArray
            Data array to store
        mask : NDArray, optional
            Mask array to use (see `set_mask`). If None and preserve_mask=True,
            keeps existing mask and layers. If None and preserve_mask=False,
            creates new zero mask (with NaNs masked) and clears the layers.
        preserve_mask : bool, default False
            If True and mask is None, preserve the existing mask and layers
            for this key. Ignored if mask is explicitly provided.
        
        Examples
        --------
        >>> d = EyeDataDict(left_pupil=[1., 2., 3.])
        >>> d.set_mask("left_pupil", [0, 1, 0])
        >>> d.set_with_mask("left_pupil", [4., 5., 6.], preserve_mask=True)
        >>> d.mask["left_pupil"]
        array([0, 1, 0])
        >>> d.set_with_mask("left_pupil", [4., 5., 6.], mask=[1, 0, 0])
        >>> d.mask["left_pupil"]
        array([1, 0, 0])
        >>> d.set_with_mask("left_pupil", [4., np.nan, 6.])  # fresh mask
        >>> d.mask["left_pupil"]
        array([0, 1, 0])
        """
        if value is None or len(value) == 0:
            return
        
        value = np.array(value)
        
        # Shape validation
        if self.length > 0 and self.shape is not None:
            if value.shape != self.shape:
                raise ValueError(
                    f"Array must have shape {self.shape}, got {value.shape}"
                )
        if self.length == 0 or self.shape is None:
            self.length = value.shape[0]
            self.shape = value.shape
        if np.any(np.array(self.shape) != np.array(value.shape)):
            raise ValueError("Array must have same dimensions as existing arrays")
        
        key = self._validate_key(key)
        
        value_float = value.astype(float)

        existed = key in self.data
        # Store data
        self.data[key] = value_float
        self._init_rec_layers()
        
        # Handle mask
        if mask is not None and existed:
            # Explicit mask provided
            self.set_mask(key, mask)
        elif mask is not None:
            self.layers[key] = np.zeros(self.shape, dtype=LAYER_DTYPE)
            if np.any(mask):
                self.set_layer(key, "user", mask)
        elif preserve_mask and existed:
            # Preserve existing mask - do nothing
            pass
        else:
            # Create new mask (default behavior, same as __setitem__)
            self.layers[key] = np.zeros(self.shape, dtype=LAYER_DTYPE)

    def _init_rec_layers(self) -> None:
        """Create empty recording-wide layers once the length is known."""
        if self.rec_layers is None:
            self.rec_layers = np.zeros(self.shape, dtype=LAYER_DTYPE)

    def _set_channel(self, key: str, values: NDArray, layers: NDArray) -> None:
        """Set values and layers of `key` as given (no other rules)."""
        self.set_with_mask(key, values, mask=np.zeros(np.shape(values), dtype=bool))
        self.layers[key] = np.asarray(layers, dtype=LAYER_DTYPE).copy()

    def __delitem__(self, key) -> None:
        if isinstance(key, tuple):
            key = _join_key(key)
        del self.data[key]
        del self.layers[key]

    def _new_key(self, old, new, overwrite: bool) -> tuple[str, str]:
        """`old` and `new` as keys for :meth:`rename` and :meth:`copy_key`;
        an error if `old` does not exist, `new` is `old` or exists (unless
        `overwrite`)."""
        old = _join_key(old) if isinstance(old, tuple) else old
        if old not in self.data:
            raise KeyError(f"No key {old!r}; available: {list(self.data)}")
        new = self._validate_key(new)
        if new == old:
            raise ValueError(f"The new key is the old one ({old!r})")
        if new in self.data and not overwrite:
            raise ValueError(f"Key {new!r} exists already (overwrite=True replaces it)")
        return old, new

    def rename(self, old: str | tuple[str, str], new: str | tuple[str, str],
               overwrite: bool = False) -> None:
        """Rename the key `old` to `new`, with its values and mask layers.

        The key keeps its position (the order of the keys).

        Parameters
        ----------
        old, new : str or tuple
            the keys (e.g., ``"left_pupil"`` or ``("left", "pupil")``)
        overwrite : bool
            replace `new` if it exists (else an error)

        Raises
        ------
        KeyError
            if `old` does not exist
        ValueError
            if `new` exists (and not `overwrite`) or is `old`

        Examples
        --------
        >>> d = EyeDataDict(left_pupil=[1., 2.], left_x=[3., 4.])
        >>> d.rename("left_pupil", "left_pupilraw")
        >>> list(d)
        ['left_pupilraw', 'left_x']
        """
        old, new = self._new_key(old, new, overwrite)
        if new in self.data:
            del self[new]
        self.data = {new if k == old else k: v for k, v in self.data.items()}
        self.layers = {new if k == old else k: v for k, v in self.layers.items()}

    def copy_key(self, old: str | tuple[str, str], new: str | tuple[str, str],
                 overwrite: bool = False) -> None:
        """Copy the key `old` to `new`, with its values and mask layers.

        A new key comes last; an existing one (with `overwrite`) keeps its
        position.

        Parameters
        ----------
        old, new : str or tuple
            the keys (e.g., ``"left_pupil"`` or ``("left", "pupil")``)
        overwrite : bool
            replace `new` if it exists (else an error)

        Raises
        ------
        KeyError
            if `old` does not exist
        ValueError
            if `new` exists (and not `overwrite`) or is `old`

        Examples
        --------
        >>> d = EyeDataDict(left_pupil=[1., 2.])
        >>> d.copy_key("left_pupil", "left_pupilraw")
        >>> list(d)
        ['left_pupil', 'left_pupilraw']
        """
        old, new = self._new_key(old, new, overwrite)
        self.data[new] = self.data[old].copy()
        self.layers[new] = self.layers[old].copy()

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)
    
    def __len__(self) -> int:
        return self.length
    
    def __repr__(self) -> str:
        r="EyeDataDict(vars=%i,n=%i,shape=%s): \n"%(len(self.data), self.length, str(self.shape))
        for k,v in self.data.items():
            r+="  %s (%s): "%(k,v.dtype)
            r+=", ".join(str(_round_values(x)) for x in v.flat[0:(min(5,self.length))])
            if self.length>5:
                r+="..."
            r+="\n"
        return r

    def _validate_key(self, key: Union[str, Tuple[str, str]]) -> str:
        """Validate and normalize key format.

        Tuple keys ``(eye, variable)`` are joined with ``_``; the eye name may
        not contain ``_``, since the variable is everything after the first
        ``_`` (e.g., ``("my_eye", "pupil")`` would be read back as eye
        ``"my"``, variable ``"eye_pupil"``).
        """
        if not isinstance(key, (str, tuple)):
            raise TypeError("Key must be string or tuple")
        if isinstance(key, tuple):
            key = _join_key(key)
        if "_" not in key:
            raise ValueError("Key must be in format 'eye_variable'")
        return key

    @property
    def mask(self) -> Mapping:
        """Mask of each key under the default mask policy (read-only
        mapping key -> int array, 1: masked; see `get_policy_mask`).

        The arrays are read-only.
        """
        return _PolicyMask(self)

    # --- layers -----------------------------------------------------------

    def layer_bits(self, names, create: bool = False) -> int:
        """
        Bit mask of the layers `names` (0 for layers that are not registered).

        Parameters
        ----------
        names : str or list of str
            layer name(s)
        create : bool, optional
            register layers that are not registered yet (next free bit)

        Returns
        -------
        int
            the bits of the layers OR-ed together

        Raises
        ------
        ValueError
            if a new layer is needed but all `MAX_LAYERS` bits are used
        """
        if isinstance(names, str):
            names = [names]
        bits = 0
        for name in names:
            if name not in self.layer_names:
                if not create:
                    continue
                if len(self.layer_names) >= MAX_LAYERS:
                    raise ValueError(f"cannot add layer {name!r}: all {MAX_LAYERS} layers "
                                     f"are used ({', '.join(self.layer_names)})")
                self.layer_names.append(name)
            bits |= 1 << self.layer_names.index(name)
        return bits

    def _masking_bits(self, policy) -> int:
        """Bit mask of the layers that make a sample unusable under `policy`
        (``"*"`` resolved to the registered layers, without `exclude`)."""
        return _masking_bits(self.layer_names, policy)

    def _missing_bits(self, policy="default") -> LAYER_DTYPE:
        """Bit mask of the layers that make a sample unusable under `policy`,
        without those of `unless` (which make samples usable)."""
        policy = _as_policy(policy)
        return LAYER_DTYPE(self._masking_bits(policy) & ~self.layer_bits(policy.unless))

    def get_layer(self, key: str, name: str) -> NDArray:
        """Boolean array that is True where layer `name` is set for `key`."""
        return (self.layers[key] & self.layer_bits(name)) != 0

    def set_layer(self, key: str, name: str, mask: NDArray, replace: bool = False) -> None:
        """
        Set layer `name` of `key` where `mask` is True.

        Parameters
        ----------
        key : str
            key of the data (e.g., "left_pupil")
        name : str
            layer name (registered if new)
        mask : array-like of bool
            one value per sample
        replace : bool, optional
            clear the layer first (True) or add to it (False, default)
        """
        if key not in self.data:
            raise KeyError(f"No data for key {key}")
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError(f"Mask must have shape {self.shape}")
        bit = LAYER_DTYPE(self.layer_bits(name, create=True))
        if replace:
            self.layers[key] &= ~bit
        self.layers[key][mask] |= bit

    def clear_layer(self, key: str, name: str, where: Optional[NDArray] = None) -> None:
        """Clear layer `name` of `key` everywhere or at the samples `where`
        (an index, e.g. a boolean array or ``np.s_[10:20]``)."""
        bit = LAYER_DTYPE(self.layer_bits(name))
        if bit:
            if where is None:
                self.layers[key] &= ~bit
            else:
                self.layers[key][where] &= ~bit

    def get_rec_layer(self, name: str) -> NDArray:
        """Boolean array that is True where the recording-wide layer `name` is set."""
        if self.rec_layers is None:
            return np.zeros(self.length, dtype=bool)
        return (self.rec_layers & self.layer_bits(name)) != 0

    def set_rec_layer(self, name: str, mask: NDArray, replace: bool = False) -> None:
        """
        Set the recording-wide layer `name` (all keys) where `mask` is True.

        Parameters
        ----------
        name : str
            layer name (registered if new)
        mask : array-like of bool
            one value per sample
        replace : bool, optional
            clear the layer first (True) or add to it (False, default)
        """
        if self.rec_layers is None:
            raise KeyError("No data")
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError(f"Mask must have shape {self.shape}")
        bit = LAYER_DTYPE(self.layer_bits(name, create=True))
        if replace:
            self.rec_layers &= ~bit
        self.rec_layers[mask] |= bit

    def clear_rec_layer(self, name: str) -> None:
        """Clear the recording-wide layer `name`."""
        bit = LAYER_DTYPE(self.layer_bits(name))
        if bit and self.rec_layers is not None:
            self.rec_layers &= ~bit

    def get_policy_mask(self, key: str, policy="default") -> NDArray:
        """
        Boolean mask of `key` under `policy` (True: unusable sample).

        Parameters
        ----------
        key : str
            key of the data (e.g., "left_pupil")
        policy : str, MaskPolicy or list of str
            a predefined policy (see `POLICIES`), a :class:`MaskPolicy`, or
            a list of layers (each of them masks a sample; NaN as well)

        Raises
        ------
        ValueError
            if the policy names a layer that is neither a standard layer
            nor registered
        """
        return _policy_mask(self.layers[key], self.layer_names, policy, self.data[key],
                            self.rec_layers)

    def _set_state(self, st: dict) -> None:
        """Set data and layers from a state; length and shape follow from them."""
        super()._set_state(st)
        self.layer_names = [str(name) for name in self.layer_names]
        first = next(iter(self.data.values()), None)
        self.length = 0 if first is None else first.shape[0]
        self.shape = None if first is None else first.shape
        if self.rec_layers is not None:
            self.rec_layers = np.asarray(self.rec_layers, dtype=LAYER_DTYPE)
        elif first is not None:
            self._init_rec_layers()

    def copy(self) -> 'EyeDataDict':
        """Create a deep copy of the dictionary (data and masks)."""
        return self._subset(list(self.data))

    def set_mask(self, key: str, mask: NDArray, layer: str = "user") -> None:
        """Set mask for a specific key.

        Afterwards, ``self.mask[key]`` (the mask under the default policy)
        equals `mask`: samples that are not masked in `mask` are removed
        from the layers of the key that mask them, samples that were not
        masked yet are added to `layer` (default ``"user"``; where they are
        interpolated, the ``"interpolated"`` layer is cleared, as it would
        make them usable). NaN values and the recording-wide layers (e.g.,
        excluded periods) are not changed, so these samples stay masked.

        Parameters
        ----------
        key : str
            Key of the data (e.g., "left_pupil")
        mask : array-like
            Mask array (1 for masked, 0 for valid values) with the same shape
            as the data; converted to int
        layer : str, optional
            layer for the newly masked samples (default ``"user"``)

        Raises
        ------
        KeyError
            if there is no data for `key`
        ValueError
            if `mask` does not have the same shape as the data
        """
        if key not in self.data:
            raise KeyError(f"No data for key {key}")
        mask = np.asarray(mask)
        if mask.shape != self.shape:
            raise ValueError(f"Mask must have shape {self.shape}")
        mask = mask.astype(bool)
        default = POLICIES["default"]
        # the layers of missing data (not those that make samples usable)
        bits = self._missing_bits(default)
        self.layers[key][~mask] &= ~bits
        new = mask & ~self.get_policy_mask(key)
        if new.any():
            for name in default.unless:
                self.clear_layer(key, name, new)
            self.set_layer(key, layer, new)

    def add_mask(self, key: str, where) -> None:
        """Mask the samples `where` of `key` (``"user"`` layer; existing masks are kept).

        Parameters
        ----------
        key : str
            Key of the data (e.g., "left_pupil")
        where : array-like of bool, slice, int or array of int
            the samples to mask: a boolean array (one value per sample,
            True: mask the sample) or any index, e.g. ``np.s_[10:20]``

        Raises
        ------
        KeyError
            if there is no data for `key`
        """
        if key not in self.data:
            raise KeyError(f"No data for key {key}")
        mask = np.zeros(self.shape, dtype=bool)
        mask[where] = True
        if mask.any():
            self.set_layer(key, "user", mask)

    def get_mask(self, key: str = None) -> NDArray:
        """Get mask for a specific key or joint mask across all keys.
        
        Parameters
        ----------
        key : str, optional
            Key to get mask for. If None, returns logical OR of all masks.
            
        Returns
        -------
        NDArray
            Mask array for specified key, or joint mask if no key given.
        """
        if key is not None:
            return self.mask[key]
        
        # Get joint mask across all keys
        joint_mask = np.zeros(self.shape, dtype=int)
        for mask in self.mask.values():
            joint_mask = np.logical_or(joint_mask, mask)
        return joint_mask

    @property
    def variables(self) -> List[str]:
        """List of all available variables."""
        return self.get_available_variables()

    @property
    def eyes(self) -> List[str]:
        """List of all available eyes."""
        return self.get_available_eyes()

    def get_size(self) -> ByteSize:
        """Return the size of the dictionary in bytes.
        
        Returns
        -------
        ByteSize
            Total size in bytes.
        """
        total_size = 0
        for arr in self.data.values():
            total_size += arr.nbytes
        for arr in self.layers.values():
            total_size += arr.nbytes
        if self.rec_layers is not None:
            total_size += self.rec_layers.nbytes
        return ByteSize(total_size)

    def count_masked(self, per_key: bool = False) -> Union[int, Dict[str, int]]:
        """Count the number of missing values based on masks.
        
        Parameters
        ----------
        per_key : bool, optional
            If True, return a dictionary with counts per key.
            If False, return maximum count across all keys.
            Default is False.
            
        Returns
        -------
        Union[int, Dict[str, int]]
            If per_key is False, returns maximum number of missing values across all keys.
            If per_key is True, returns a dictionary mapping keys to their missing value counts.
            
        Examples
        --------
        >>> d = EyeDataDict(left_x=[1,2,3], left_y=[4,5,6])
        >>> d.set_mask("left_x", [0,1,0])  # second value is missing
        >>> d.set_mask("left_y", [1,0,1])  # first and last values are missing
        >>> d.count_masked()  # max missing values
        2
        >>> d.count_masked(per_key=True)  # missing values per key
        {'left_x': 1, 'left_y': 2}
        """
        if per_key:
            return {key: int(np.sum(mask)) for key, mask in self.mask.items()}
        else:
            return max(int(np.sum(mask)) for mask in self.mask.values())


    # ------------------------------------------------------------------
    # Operations on all channels (used by EyeData)
    # ------------------------------------------------------------------

    def _take(self, keep) -> 'EyeDataDict':
        """New EyeDataDict with the samples where `keep` is True (values,
        masks and layers)."""
        nd = EyeDataDict()
        nd.layer_names = list(self.layer_names)
        for k, v in self.items():
            nd._set_channel(k, v[keep], self.layers[k][keep])
        if self.rec_layers is not None:
            nd.rec_layers = self.rec_layers[keep].copy()
        return nd

    def _insert(self, n, pos, value) -> 'EyeDataDict':
        """New EyeDataDict of length `n` with the samples of this one at `pos`;
        new samples hold `value` and are masked as missing (NaN, or the
        ``"user"`` layer if `value` is not NaN; no other layers)."""
        nd = EyeDataDict()
        nd.layer_names = list(self.layer_names)
        missing = 0 if np.isnan(value) else nd.layer_bits("user", create=n > len(pos))
        for k, v in self.items():
            nv = np.full(n, value, dtype=float)
            nl = np.full(n, missing, dtype=LAYER_DTYPE)  # inserted = missing
            nv[pos] = v
            nl[pos] = self.layers[k]
            nd._set_channel(k, nv, nl)
        if self.rec_layers is not None:
            nd.rec_layers = np.zeros(n, dtype=LAYER_DTYPE)
            nd.rec_layers[pos] = self.rec_layers
        return nd

    def _decimate(self, factor, policy="default") -> 'EyeDataDict':
        """
        New EyeDataDict with the samples decimated by the integer `factor`.

        Each window of `factor` samples becomes one sample (the last window
        may be shorter): values are the mean of the samples that are usable
        under the mask `policy`. A layer (e.g., ``"blink"``) is set for a new
        sample if it covers more than half of the samples in the window (also
        the recording-wide layers, e.g. excluded periods). A new sample whose
        window has no usable sample holds the mean of the stored values and
        stays unusable: if the layers that cover more than half of the window
        do not make it unusable, it gets the layers of its samples that make
        them unusable under `policy`; if that is not enough either (e.g., the
        recording-wide layers cover only half of it), its value is NaN.
        """
        from ..signal import baseline
        nd = EyeDataDict()
        nd.layer_names = list(self.layer_names)
        pol = _as_policy(policy)
        # layers that make a sample unusable under the policy
        masking = self._missing_bits(pol)
        if self.rec_layers is not None:
            nd.rec_layers = _decimate_layers(self.rec_layers, factor)
        for k, v in self.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
                y = baseline.downsample(np.where(self.get_policy_mask(k, policy), np.nan, v), factor)
                stored = baseline.downsample(v, factor)
            allmasked = np.isnan(y)
            y[allmasked] = stored[allmasked]
            nd._set_channel(k, y, _decimate_layers(self.layers[k], factor))
            # a window whose samples are all unusable stays unusable: if the
            # layers that cover more than half of it do not make it unusable,
            # it gets the masking layers of its samples (if there are none,
            # all its values are NaN, and so is the new value)
            nonan = MaskPolicy(pol.layers, pol.unless, nan=False, exclude=pol.exclude)
            todo = allmasked & ~nd.get_policy_mask(k, nonan)
            if todo.any():
                present = np.bitwise_or.reduceat(self.layers[k] & masking,
                                                 np.arange(0, len(v), factor))
                nd.layers[k][todo] |= present[todo]
                # still usable (e.g., the window was half excluded and half
                # NaN; the recording-wide layer covers only half of it): NaN
                nd.data[k][todo & ~nd.get_policy_mask(k, nonan)] = np.nan
        return nd

    def _merge_usage(self, keys, policy) -> NDArray:
        """
        Which eyes (rows, one per key in `keys`) go into each
        sample of a merged channel: the samples that are usable under `policy`,
        but recorded samples first (an interpolated sample is used only where no
        eye has a usable sample that is not interpolated). A column is all False
        where no eye is usable.
        """
        usable = np.stack([~self.get_policy_mask(k, policy) for k in keys])
        recorded = usable & ~np.stack([self.get_layer(k, "interpolated") for k in keys])
        return np.where(recorded.any(axis=0), recorded, usable)

    def _store_merged(self, key, values, keys, used, masked, policy) -> None:
        """
        Store merged `values` as `key` with the layers that are set in all
        eyes that went into a sample (`used`, see `_merge_usage`; in all eyes
        where none did). Samples in `masked` that are still usable under
        `policy` with these layers get the ``"user"`` layer.
        """
        layers = np.stack([self.layers[k] for k in keys])
        sel = np.where(used.any(axis=0), used, True)
        allbits = np.iinfo(LAYER_DTYPE).max
        merged = np.bitwise_and.reduce(np.where(sel, layers, allbits), axis=0)
        self._set_channel(key, values, merged.astype(LAYER_DTYPE))
        rest = masked & ~self.get_policy_mask(key, policy)
        if rest.any():
            self.set_layer(key, "user", rest)
