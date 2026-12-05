from typing import Annotated

from huggingface_hub import HfApi

from llm_lab.dependencies import Depends
from llm_lab.jobs.hf import HfJobRunner, HfJobsApi
from llm_lab.secrets import LocalSecretReader
from llm_lab.settings import SettingsDep


def get_hf_jobs_api() -> HfJobsApi:
    # HfApi reads the token from HF_TOKEN or from the login of `hf auth login`.
    return HfApi()


type HfJobsApiDep = Annotated[HfJobsApi, Depends(get_hf_jobs_api)]


def get_hf_job_runner(settings: SettingsDep, api: HfJobsApiDep) -> HfJobRunner:
    return HfJobRunner(settings, api, LocalSecretReader())


type HfJobRunnerDep = Annotated[HfJobRunner, Depends(get_hf_job_runner)]
