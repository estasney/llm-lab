import hashlib
import shutil
import subprocess
from pathlib import Path

from llm_lab_runtime.errors import CommandError
from llm_lab_runtime.jobs.protocol import JobCode
from llm_lab_runtime.settings import Settings


class WheelBuilder:
    def __init__(self, settings: Settings) -> None:
        self.directory = settings.job_builds_dir

    def build(self, job_name: str, project: Path) -> JobCode:
        directory = self.directory / job_name
        if directory.exists():
            shutil.rmtree(directory)
        command = ["uv", "build", "--wheel", "--out-dir", str(directory), str(project)]
        try:
            build = subprocess.run(command, check=False, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise CommandError("uv is not installed. llm-lab uses uv to build the project of a job.") from error
        if build.returncode != 0:
            raise CommandError(f"uv could not build a wheel of the project {project}: {build.stderr.strip()}")
        match sorted(directory.glob("*.whl")):
            case [wheel]:
                with wheel.open("rb") as file:
                    return JobCode(wheel=wheel, digest=hashlib.file_digest(file, "sha256").hexdigest())
            case wheels:
                raise CommandError(f"The build of the project {project} made {len(wheels)} wheels, not one wheel.")
