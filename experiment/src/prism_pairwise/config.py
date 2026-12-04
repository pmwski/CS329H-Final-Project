# loads the config, [paths] are relative to the workspace
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


class Config:
    """experiment config with paths resolved against the workspace."""
    def __init__(self,path,data):
        self.path=path; self.data=data

    @property
    def workspace(self):
        return (self.path.parent/self.data["paths"]["workspace"]).resolve()

    def p(self,key):
        """absolute path of a [paths] entry."""
        return (self.workspace/self.data["paths"][key]).resolve()

    @property
    def run_dir(self):
        return self.p("runs")/self.data["run_name"]

    def sub(self,*parts):
        """a subfolder of the run dir, created if missing."""
        d=self.run_dir.joinpath(*parts); d.mkdir(parents=True,exist_ok=True); return d

    def __getitem__(self,key):
        return self.data[key]

    def model_ref(self,alias):
        pins=self.data["pins"]; return pins[alias],pins[f"{alias}_revision"]


def load_config(path):
    """reads the toml config."""
    path=Path(path).resolve()
    with open(path,"rb") as f:
        data=tomllib.load(f)
    return Config(path=path,data=data)
