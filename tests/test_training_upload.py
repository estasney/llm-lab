from dataclasses import dataclass, field

from llm_lab.runtime.training.output import TrainingOutput
from llm_lab.runtime.training.upload import upload_output


@dataclass
class FakeHub:
    calls: list[tuple[str, tuple[object, ...]]] = field(default_factory=list)

    def create_repo(self, repo_id: str, *, private: bool, exist_ok: bool) -> object:
        self.calls.append(("create_repo", (repo_id, private, exist_ok)))
        return None

    def upload_folder(self, *, repo_id: str, folder_path: str) -> object:
        self.calls.append(("upload_folder", (repo_id, folder_path)))
        return None

    def sync_bucket(self, source: str, dest: str) -> object:
        self.calls.append(("sync_bucket", (source, dest)))
        return None


def test_upload_does_nothing_for_an_output_without_an_upload() -> None:
    """
    Arrange: an output with a directory and no upload.
    Act: upload the output.
    Assert: the Hub client received no call.
    """
    hub = FakeHub()

    upload_output(TrainingOutput.model_validate({"directory": "/workspace/artifacts"}), hub)

    assert hub.calls == [], f"Expected no call, got {hub.calls}."


def test_upload_creates_the_private_repository_and_then_uploads_the_directory_to_it() -> None:
    """
    Arrange: an output with a directory and an upload to a Hub repository.
    Act: upload the output.
    Assert: the Hub client first created the repository as private and accepted an existing one, and then uploaded
        the directory to it.
    """
    hub = FakeHub()
    output = TrainingOutput.model_validate(
        {"directory": "/workspace/artifacts", "upload": {"kind": "hub", "repository": "acme/adapter"}}
    )

    upload_output(output, hub)

    expected = [
        ("create_repo", ("acme/adapter", True, True)),
        ("upload_folder", ("acme/adapter", "/workspace/artifacts")),
    ]
    assert hub.calls == expected, f"Expected {expected}, got {hub.calls}."


def test_upload_syncs_the_directory_to_the_path_in_the_bucket() -> None:
    """
    Arrange: an output with a directory and an upload to a path in a bucket.
    Act: upload the output.
    Assert: the Hub client synced the directory to the bucket URL with that path.
    """
    hub = FakeHub()
    output = TrainingOutput.model_validate(
        {"directory": "/workspace/artifacts", "upload": {"kind": "bucket", "bucket": "acme/runs", "path": "dpo/first"}}
    )

    upload_output(output, hub)

    expected = [("sync_bucket", ("/workspace/artifacts", "hf://buckets/acme/runs/dpo/first"))]
    assert hub.calls == expected, f"Expected {expected}, got {hub.calls}."
