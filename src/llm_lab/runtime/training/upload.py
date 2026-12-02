from typing import Protocol, assert_never

from llm_lab.runtime.training.output import BucketUpload, HubUpload, TrainingOutput


class HubClient(Protocol):
    def create_repo(self, repo_id: str, *, private: bool, exist_ok: bool) -> object: ...

    def upload_folder(self, *, repo_id: str, folder_path: str) -> object: ...

    def sync_bucket(self, source: str, dest: str) -> object: ...


def upload_output(output: TrainingOutput, hub: HubClient) -> None:
    match output.upload:
        case None:
            pass
        case HubUpload(repository=repository, private=private):
            hub.create_repo(repository, private=private, exist_ok=True)
            hub.upload_folder(repo_id=repository, folder_path=output.directory)
        case BucketUpload(bucket=bucket, path=path):
            hub.sync_bucket(output.directory, f"hf://buckets/{bucket}/{path}")
        case _:
            assert_never(output.upload)
