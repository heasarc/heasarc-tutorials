#  This code is a part of the HEASARC-tutorials project, created by David J Turner (djturner@umbc.edu)
#  Generative AI tools were used in the creation of this file.

import argparse
import os
import pathlib
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple
from warnings import warn

import requests
from requests.exceptions import HTTPError, RequestException

WORKFLOW_URL_RE = re.compile(r"/workflow/([0-9a-fA-F-]+)/job/")


def _run_git(repo_dir: pathlib.Path, args: List[str]) -> Optional[str]:
    """Runs a git command in repo_dir and returns stripped stdout on success."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        output = result.stdout.strip()
        return output if output else None
    except (subprocess.SubprocessError, OSError):
        return None


def _add_commit_and_pr_parent(
    repo_dir: pathlib.Path, sha: Optional[str], candidates: List[str]
) -> None:
    """Adds a merge commit's PR head parent (sha^2) and sha itself to candidates."""
    if not sha:
        return
    second_parent = _run_git(repo_dir, ["rev-parse", "--verify", f"{sha}^2"])
    if second_parent and second_parent not in candidates:
        candidates.append(second_parent)
    if sha not in candidates:
        candidates.append(sha)


def get_candidate_commits(
    repo_dir: pathlib.Path, head_commit: str, md_path: str
) -> List[str]:
    """Determines candidate commit SHAs where CircleCI built a given notebook.

    Checks, in priority order:
    1. The second parent (PR head) and commit of ``head_commit`` (current main HEAD).
    2. The second parent (PR head) and commit of the most recent first-parent merge
       on main that modified ``md_path``.
    3. The most recent commit on any branch that directly modified ``md_path``.
    """
    candidates: List[str] = []
    _add_commit_and_pr_parent(repo_dir, head_commit, candidates)

    first_parent_sha = _run_git(
        repo_dir, ["log", "--first-parent", "-n", "1", "--format=%H", "--", md_path]
    )
    _add_commit_and_pr_parent(repo_dir, first_parent_sha, candidates)

    last_touch_sha = _run_git(
        repo_dir, ["log", "-n", "1", "--format=%H", "--", md_path]
    )
    _add_commit_and_pr_parent(repo_dir, last_touch_sha, candidates)

    return candidates


def get_workflow_ids_from_github(
    repo: str, commit_sha: str, github_token: Optional[str]
) -> List[str]:
    """Extracts CircleCI workflow IDs from GitHub commit statuses for commit_sha."""
    url = f"https://api.github.com/repos/{repo}/commits/{commit_sha}/statuses"
    headers = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    workflow_ids: List[str] = []
    try:
        response = requests.get(
            url, headers=headers, params={"per_page": 100}, timeout=30
        )
        response.raise_for_status()
        statuses = response.json()
        if not isinstance(statuses, list):
            return []

        for status in statuses:
            if (
                status.get("context") == "ci/circleci: pr-build-docs"
                and status.get("state") == "success"
            ):
                target_url = status.get("target_url") or ""
                match = WORKFLOW_URL_RE.search(target_url)
                if match:
                    wf_id = match.group(1)
                    if wf_id not in workflow_ids:
                        workflow_ids.append(wf_id)
    except (HTTPError, RequestException, ValueError) as e:
        print(f"Error querying GitHub commit statuses for {commit_sha}: {e}")

    return workflow_ids


def _fetch_job_artifacts(
    project_slug: str, job_num: Any, headers: Dict[str, str]
) -> List[Dict[str, Any]]:
    """Fetches all paginated artifacts for a single CircleCI job."""
    art_url = f"https://circleci.com/api/v2/project/{project_slug}/{job_num}/artifacts"
    artifacts: List[Dict[str, Any]] = []
    page_token: Optional[str] = None

    while True:
        params = {"page-token": page_token} if page_token else None
        art_response = requests.get(art_url, headers=headers, params=params, timeout=30)
        art_response.raise_for_status()
        data = art_response.json()
        artifacts.extend(data.get("items") or [])
        page_token = data.get("next_page_token")
        if not page_token:
            break

    return artifacts


def get_workflow_artifacts(
    project_slug: str,
    workflow_id: str,
    token: str,
    workflow_cache: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Fetches artifacts for successful pr-build-docs jobs in a CircleCI workflow."""
    if workflow_id in workflow_cache:
        return workflow_cache[workflow_id]

    headers = {"Circle-Token": token}
    artifacts: List[Dict[str, Any]] = []
    try:
        jobs_url = f"https://circleci.com/api/v2/workflow/{workflow_id}/job"
        jobs_response = requests.get(jobs_url, headers=headers, timeout=30)
        jobs_response.raise_for_status()
        jobs = jobs_response.json().get("items") or []

        for job in jobs:
            if job.get("status") == "success" and job.get("name") == "pr-build-docs":
                job_num = job["job_number"]
                artifacts.extend(_fetch_job_artifacts(project_slug, job_num, headers))
    except (HTTPError, RequestException, KeyError, ValueError) as e:
        print(f"Error fetching CircleCI workflow {workflow_id} artifacts: {e}")
        return artifacts

    workflow_cache[workflow_id] = artifacts
    return artifacts


def fetch_recent_pipelines(
    project_slug: str, token: str, max_pages: int = 2
) -> List[Dict[str, Any]]:
    """Fetches recent CircleCI pipelines for the project across up to max_pages."""
    url = f"https://circleci.com/api/v2/project/{project_slug}/pipeline"
    headers = {"Circle-Token": token}
    pipelines: List[Dict[str, Any]] = []
    page_token: Optional[str] = None

    try:
        for _ in range(max_pages):
            params = {"page-token": page_token} if page_token else None
            response = requests.get(url, headers=headers, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            pipelines.extend(data.get("items") or [])
            page_token = data.get("next_page_token")
            if not page_token:
                break
    except (HTTPError, RequestException, ValueError) as e:
        print(f"Error fetching CircleCI pipelines: {e}")

    return pipelines


def pipeline_matches_commit(pipeline: Dict[str, Any], commit_sha: str) -> bool:
    """Checks whether a CircleCI pipeline corresponds to commit_sha."""
    vcs_rev = (pipeline.get("vcs") or {}).get("revision")
    git_sha = ((pipeline.get("trigger_parameters") or {}).get("git") or {}).get(
        "commit_sha"
    )
    return commit_sha in (vcs_rev, git_sha)


def get_pipeline_artifacts(
    project_slug: str,
    pipeline_id: str,
    token: str,
    workflow_cache: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Fetches pr-build-docs artifacts for all workflows in a CircleCI pipeline."""
    headers = {"Circle-Token": token}
    artifacts: List[Dict[str, Any]] = []
    try:
        wf_url = f"https://circleci.com/api/v2/pipeline/{pipeline_id}/workflow"
        wf_response = requests.get(wf_url, headers=headers, timeout=30)
        wf_response.raise_for_status()
        workflows = wf_response.json().get("items") or []

        for wf in workflows:
            wf_id = wf.get("id")
            if wf_id:
                artifacts.extend(
                    get_workflow_artifacts(
                        project_slug, wf_id, token, workflow_cache
                    )
                )
    except (HTTPError, RequestException, ValueError) as e:
        print(f"Error fetching workflows for CircleCI pipeline {pipeline_id}: {e}")

    return artifacts


def find_artifact_for_notebook(
    md_path: str,
    artifact_suffix: str,
    candidate_commits: List[str],
    repo: str,
    project_slug: str,
    circle_token: str,
    github_token: Optional[str],
    pipelines: Optional[List[Dict[str, Any]]],
    commit_artifacts_cache: Dict[str, List[Dict[str, Any]]],
    workflow_cache: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Optional[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Searches candidate commits for a notebook's executed .ipynb artifact."""
    for sha in candidate_commits:
        if sha not in commit_artifacts_cache:
            sha_artifacts: List[Dict[str, Any]] = []
            # 1. Look up exact CircleCI workflow IDs recorded on GitHub commit statuses
            wf_ids = get_workflow_ids_from_github(repo, sha, github_token)
            for wf_id in wf_ids:
                sha_artifacts.extend(
                    get_workflow_artifacts(
                        project_slug, wf_id, circle_token, workflow_cache
                    )
                )

            # 2. If GitHub statuses had no matching artifacts, check pipeline revisions
            if not sha_artifacts:
                if pipelines is None:
                    pipelines = fetch_recent_pipelines(project_slug, circle_token)
                for pipeline in pipelines:
                    if pipeline_matches_commit(pipeline, sha):
                        sha_artifacts.extend(
                            get_pipeline_artifacts(
                                project_slug,
                                pipeline["id"],
                                circle_token,
                                workflow_cache,
                            )
                        )

            commit_artifacts_cache[sha] = sha_artifacts

        for art in commit_artifacts_cache[sha]:
            if (art.get("path") or "").endswith(artifact_suffix):
                print(f"Found artifact for {md_path} from commit {sha}")
                return art, pipelines

    return None, pipelines


def main() -> None:
    """CLI entry point for downloading executed notebook artifacts from CircleCI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--files", required=True)
    parser.add_argument(
        "--repo-dir",
        default="main-branch",
        help=(
            "Path to the local git repository checkout used to inspect "
            "commit history."
        ),
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Warn on missing CircleCI artifacts instead of exiting with code 1.",
    )
    args = parser.parse_args()

    token = os.getenv("CIRCLE_TOKEN", "")
    project_slug = os.getenv("PROJECT_SLUG", "")
    github_token = os.getenv("GITHUB_TOKEN")

    repo_dir = pathlib.Path(args.repo_dir)
    if not repo_dir.exists():
        repo_dir = pathlib.Path(".")

    output_dir = pathlib.Path("downloaded_artifacts")
    output_dir.mkdir(exist_ok=True)

    commit_artifacts_cache: Dict[str, List[Dict[str, Any]]] = {}
    workflow_cache: Dict[str, List[Dict[str, Any]]] = {}
    pipelines: Optional[List[Dict[str, Any]]] = None

    # This keeps track of whether we've found an executed artifact for every
    #  altered markdown notebook. If any artifacts are missing, then this will
    #  get flipped to False, and we'll exit with an error at the end (unless
    #  --allow-missing was passed).
    all_nb_art_match = True
    for md_path in args.files.split(","):
        md_path = md_path.strip()
        if not md_path.startswith("tutorials/"):
            continue

        rel_path = md_path.replace("tutorials/", "", 1)
        artifact_suffix = f"executed_notebooks/{rel_path.replace('.md', '.ipynb')}"

        candidate_commits = get_candidate_commits(repo_dir, args.commit, md_path)
        matched_art, pipelines = find_artifact_for_notebook(
            md_path=md_path,
            artifact_suffix=artifact_suffix,
            candidate_commits=candidate_commits,
            repo=args.repo,
            project_slug=project_slug,
            circle_token=token,
            github_token=github_token,
            pipelines=pipelines,
            commit_artifacts_cache=commit_artifacts_cache,
            workflow_cache=workflow_cache,
        )

        if matched_art is not None:
            print(f"Downloading artifact for {md_path}")
            resp = requests.get(
                matched_art["url"], headers={"Circle-Token": token}, timeout=60
            )
            resp.raise_for_status()
            local_path = output_dir / rel_path.replace(".md", ".ipynb")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(resp.content)
        else:
            all_nb_art_match = False
            warn(f"No artifact found for {md_path}", stacklevel=2)

    if not all_nb_art_match and not args.allow_missing:
        exit(1)


if __name__ == "__main__":
    main()
