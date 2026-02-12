__all__ = ['repo', 'GitNotReadyError', 'ExperimentLogger']

from pathlib import Path
import os
from typing import Any, Callable, Optional
from flax.training import checkpoints
from flax.errors import InvalidCheckpointError

# ---------------------------------------------------------------------------
# Optional git integration (pygit2 + fastcore).  When not installed the
# ExperimentLogger simply skips commit tracking / dirty-repo checks.
# ---------------------------------------------------------------------------
try:
    import pygit2 as _git
    from fastcore.basics import patch as _patch

    @_patch
    def ignored_status(r: _git.Repository):
        states = r.status()
        return {k: v for k, v in states.items() if not r.path_is_ignored(k)}

    @_patch
    def has_changes(r: _git.Repository):
        return len(r.ignored_status()) > 0

    @_patch
    def current_commit(r: _git.Repository):
        return r.head.target

    _git_available = True
except ImportError:
    _git = None  # type: ignore[assignment]
    _git_available = False

try:
    ROOT = Path(os.path.abspath(__file__)).parent.parent
except NameError:
    ROOT = Path(os.path.abspath(".")).parent

repo = None
if _git_available:
    try:
        repo = _git.Repository(ROOT)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Optional TensorBoard writer.  Falls back to a no-op stub so the logger
# works even without tensorboardX installed.
# ---------------------------------------------------------------------------
try:
    from tensorboardX import SummaryWriter
except ImportError:
    class SummaryWriter:  # type: ignore[no-redef]
        """No-op stub when tensorboardX is not installed."""
        def __init__(self, *a, **kw):
            self._dir = a[0] if a else kw.get("logdir", ".")
            Path(self._dir).mkdir(parents=True, exist_ok=True)
        def add_scalar(self, *a, **kw): pass
        def add_image(self, *a, **kw): pass

from datetime import datetime
from dataclasses import dataclass, replace
import json
from flax.training import train_state

class GitNotReadyError(Exception): pass

@dataclass
class ExperimentLogger():
    """Module to handle logging experiments.

    While not enforced by the dataclass, treat this object as immutable.
    If the logger is ever modified, it should be returned as a new object

    Example:
    ```
    logger = ExperimentLogger("mylogs")
    exp = logger.init("first-try", "Trying to see why my loss always becomes NaN")
    ```
    """
    base_dir: Path
    git_repo: Optional[Any] = repo  # pygit2 Repository if available, else None
    exp_dir: Optional[Path] = None
    checkpoint_dir: Optional[Path] = None
    hyperparam_dir: Optional[Path] = None
    best_checkpoint_dir: Optional[Path] = None
    writer: Optional[Any] = None
    keep_best: int = 1 # How many checkpoints to keep
    metric_calculator: Callable = lambda metric: metric

    def __post_init__(self):
        self.base_dir = Path(self.base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = {}
        self._checkpoint_stack = []
        self._ckpt_uid = 0
        return self

    def init(
        self,
        use_time_dir=True,
        exp_name: Optional[str] = None,
        description=None,
        force_yes=True,
    ):
        """Create a new experiment directory"""

        dirty_repo = False
        if self.git_repo is not None:
            if self.git_repo.has_changes():
                dirty_repo = True
                if not force_yes:
                    user_inp = input("Git repo has unstaged changes. Continue? [y/N]")
                    if "y" not in user_inp.lower():
                        raise GitNotReadyError(
                            f"Git was not clean: {self.git_repo.ignored_status()}"
                        )

        curr_time = datetime.now().strftime("%Y%m%d-%H%M%S")
        if use_time_dir:
            exp_dir_name = curr_time if exp_name is None else f"{curr_time}_{exp_name}"
            exp_dir = Path(self.base_dir / exp_dir_name)
        else:
            exp_dir = Path(self.base_dir)

        new = replace(self, exp_dir=exp_dir)
        new = replace(new, writer=SummaryWriter(new.exp_dir))
        new = replace(new, checkpoint_dir=(new.exp_dir / "checkpoints"))
        new.checkpoint_dir.mkdir(exist_ok=True)
        new = replace(new, best_checkpoint_dir=(new.checkpoint_dir / "best"))
        new.best_checkpoint_dir.mkdir(exist_ok=True)

        new = replace(new, hyperparam_dir=(new.exp_dir / "hyperparams"))
        new.hyperparam_dir.mkdir(exist_ok=True)

        commit = ""
        if self.git_repo is not None:
            try:
                commit = str(self.git_repo.current_commit())
            except Exception:
                pass
        new.metadata["commit"] = commit
        new.metadata["dirty_repo"] = dirty_repo
        new.metadata["description"] = description
        new.metadata["time"] = curr_time
        new.overwrite_metadata()

        return new

    def overwrite_metadata(self):
        with open(self.exp_dir / "metadata.json", "w") as fp:
            json.dump(self.metadata, fp)

    def save_hyperparams(self, info: dict):
        fnames = list(self.hyperparam_dir.glob("*.json"))
        if len(fnames) == 0:
            max_idx = 0
        else:
            max_idx = max(
                int(f.stem.split('.')[1])
                for f in self.hyperparam_dir.glob("*.json")
            )
        fname = f"hyperparams.{max_idx+1}.json"
        with open(self.hyperparam_dir / fname, "w") as fp:
            json.dump(info, fp)

    def flax_save_checkpoint(
        self,
        state: Any,
        step: int | float,
        metric: int | float,
    ):
        """Save latest (by step) and best (by metric) checkpoints."""
        did_save = False
        try:
            checkpoints.save_checkpoint(
                self.best_checkpoint_dir, state, metric, keep=self.keep_best,
            )
            did_save = True
        except InvalidCheckpointError:
            pass

        try:
            checkpoints.save_checkpoint(self.checkpoint_dir, state, step, keep=1)
            did_save = True
        except InvalidCheckpointError:
            pass

        return did_save

    def save_latest_checkpoint(self, state: Any, step: int | float) -> bool:
        """Save only the latest checkpoint (for resume). Does not update best."""
        try:
            checkpoints.save_checkpoint(self.checkpoint_dir, state, step, keep=1)
            return True
        except InvalidCheckpointError:
            return False

    def save_best_checkpoint(self, state: Any, metric: int | float) -> bool:
        """Save only the best checkpoint (by metric; higher is better). Does not update latest."""
        try:
            checkpoints.save_checkpoint(
                self.best_checkpoint_dir, state, metric, keep=self.keep_best,
            )
            return True
        except InvalidCheckpointError:
            return False

    def maybe_save_checkpoint(
        self,
        state: Any,
        step: int,
        new_metric: Any,
        epoch: Optional[int] = None,
    ):
        savename = f"step-{step}_ckpt"
        did_save = False
        savename = f"step-{step}_{savename}"
        if epoch is not None:
            savename = f"epoch-{epoch}_{savename}"

        def save_model():
            self._ckpt_uid += 1
            checkpoints.save_checkpoint(
                self.checkpoint_dir, state, step, keep=self.keep_best,
            )
            self._checkpoint_stack.append((value, savename))
            self._checkpoint_stack = sorted(self._checkpoint_stack)

        value = self.metric_calculator(new_metric)
        nckpts = len(self._checkpoint_stack)

        if nckpts < self.keep_best:
            save_model()
            did_save = True
        elif nckpts >= self.keep_best:
            prev_val, prev_fname = self._checkpoint_stack[-1]
            if value < prev_val:
                self._checkpoint_stack.pop(-1)
                save_model()
                did_save = True

        return did_save
