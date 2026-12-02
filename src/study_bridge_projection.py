"""Numerically lossless output storage/projection for the audited upstream implementation."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import lru_cache,wraps
import hashlib
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd


# The optimization is tied to file contents, not a possibly unrelated change in
# the STUDY repo. Unknown implementations use the public feature_frame unchanged.
AUDITED="21d1ac9e06d626763995fcea0fd09cbeb8b7958934867bddd831fbfa2f5f1de0"
HELPERS=("_more","_calendar","_distribution_features","_prior_profiles","_native_and_context","_structure_extra")
CTX={"CROSS_ETH_BTC","CROSS_LEAD_LAG","CROSS_MARKET_RETURN","CROSS_MARKET_TREND","CROSS_MARKET_VOL",
     "CROSS_MARKET_BREADTH","CROSS_RELATIVE_STRENGTH"}


@lru_cache(maxsize=8)
def audited(mod):
    with Path(mod.__file__).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()==AUDITED


@lru_cache(maxsize=32)
def ancestry(mod,tf):
    """Derive helper ownership from the package's deterministic feature catalogue."""
    catalog={name:set() for name in HELPERS}
    stack=[]
    original=mod._Output
    class Trace(original):
        def add(self,family,params,value,ref=None,note=None):
            name=f"F_{self.timeframe}__{family}__{params}"
            for owner in stack:
                catalog[owner].add(name)
            return super().add(family,params,value,ref,note)
    def wrapper(fn,name):
        @wraps(fn)
        def call(*args,**kwargs):
            stack.append(name)
            try:
                return fn(*args,**kwargs)
            finally:
                stack.pop()
        return call
    idx=pd.DatetimeIndex(["2020-01-01"],tz="UTC")
    one=pd.DataFrame({k:[1.] for k in mod.REQUIRED},index=idx)
    with ExitStack() as patches:
        patches.enter_context(patch.object(mod,"_Output",Trace))
        for name in HELPERS:
            patches.enter_context(patch.object(mod,name,wrapper(getattr(mod,name),name)))
        _,meta=mod._segment(one,tf,{},idx)
    if set(meta)!=set(mod.feature_metadata(tf)):
        raise ValueError("Pinned metadata changed while constructing exact projection plan")
    return catalog


def needs_context(mod,cols):
    return not audited(mod) or any(c.split("__",2)[1] in CTX for c in cols)


def projected(mod,native,tf,context,known,cols):
    """Evaluate every requested formula on a prefix; skip only independent output families."""
    idx=pd.DatetimeIndex([known])
    if not audited(mod):
        return mod.feature_frame(native,tf,context=context,sample_index=idx).loc[known,cols].to_dict()
    wanted=set(cols)
    catalog=ancestry(mod,tf)
    original=mod._Output
    class Selected(original):
        def add(self,family,params,value,ref=None,note=None):
            if f"F_{self.timeframe}__{family}__{params}" in wanted:
                super().add(family,params,value,ref,note)
    with ExitStack() as patches:
        patches.enter_context(patch.object(mod,"_Output",Selected))
        for name,ids in catalog.items():
            if not (wanted&ids):
                patches.enter_context(patch.object(mod,name,lambda *unused:None))
        result=mod.feature_frame(native,tf,context=context,sample_index=idx)
    if set(result.columns)!=wanted:
        raise ValueError("Requested model inference feature missing from pinned replay")
    return result.loc[known,cols].to_dict()


@contextmanager
def spooled(mod,base,tf,context,wanted,work):
    """Use one full-history evaluation for each registered native feature.

    The upstream _Output.add computes/rounds each array unchanged. Move that array
    into a file-backed matrix immediately; no derived upstream feature reads the
    output dictionary. The public feature_frame still handles gap/reset semantics.
    """
    cols=list(mod.feature_metadata(tf))
    if not audited(mod):
        yield mod.feature_frame(base,tf,context=context,sample_index=wanted)
        return
    locations={k:i for i,k in enumerate(cols)}
    with tempfile.TemporaryDirectory(dir=work,prefix="spool_") as folder:
        path=Path(folder)/"features.bin"
        buf=np.memmap(path,mode="w+",dtype=np.float32,shape=(len(cols),len(wanted)))
        original=mod._Output
        class Spill(original):
            def __init__(self,timeframe,index,sampled):
                super().__init__(timeframe,index,sampled)
                self.loc=wanted.get_indexer(sampled)
                if (self.loc<0).any():
                    raise ValueError("Upstream sampled an undeclared observation")
            def add(self,family,params,value,ref=None,note=None):
                label=f"F_{self.timeframe}__{family}__{params}"
                if label in self.meta:
                    raise ValueError(f"Duplicate upstream feature {label}")
                super().add(family,params,value,ref,note)
                buf[locations[label],self.loc]=self.values.pop(label)
        try:
            # Run the identical private primitive in the same complete contiguous
            # groups as feature_frame; all inputs before each group's first gap reset.
            clean=base.loc[base[list(mod.REQUIRED)].notna().all(axis=1)]
            filled=0
            with patch.object(mod,"_Output",Spill):
                for _,segment in clean.groupby(mod._groups(clean,tf),sort=False):
                    subset=wanted[wanted.isin(segment.index)]
                    if not len(subset):
                        continue
                    _,meta=mod._segment(segment,tf,context or {},subset)
                    if set(meta)!=set(cols):
                        raise ValueError("Incomplete native feature catalogue")
                    filled+=len(subset)
            if filled!=len(wanted):
                raise ValueError("Incomplete native output observation set")
            buf.flush()
            yield pd.DataFrame(buf.T,index=wanted,columns=cols,copy=False)
        finally:
            # Release Windows mapping before the private tempfile context cleans up.
            buf.flush()
            buf._mmap.close()
