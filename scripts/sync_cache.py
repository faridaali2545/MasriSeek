"""Share generated files through ONE private Hugging Face dataset repo (never public: licence).

  python scripts/sync_cache.py push --repo masriseek-team/cache --what nbest manifest
  python scripts/sync_cache.py pull --repo masriseek-team/cache

Pushes: cache/nbest, cache/verify, data/manifest, data/queries, models, runs, results.
Needs HF_TOKEN with write access for push (Person 2 and Person 4 only).
"""
import argparse

from common import ROOT

FOLDERS = {"nbest": "cache/nbest", "verify": "cache/verify", "manifest": "data/manifest",
           "queries": "data/queries", "models": "models", "runs": "runs", "results": "results"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--what", nargs="*", default=list(FOLDERS))
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    if a.action == "push":
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(a.repo, repo_type="dataset")
        if not getattr(info, "private", True):
            raise SystemExit(f"{a.repo} is PUBLIC. Make it private first; Casablanca is CC BY-NC-ND.")
        for key in a.what:
            folder = ROOT / FOLDERS[key]
            if folder.exists():
                api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(folder),
                                  path_in_repo=FOLDERS[key], commit_message=f"sync {key}")
                print(f"pushed {FOLDERS[key]}")
    else:
        snapshot_download(a.repo, repo_type="dataset", local_dir=str(ROOT),
                          allow_patterns=[f"{FOLDERS[k]}/*" for k in a.what])
        print("pulled", ", ".join(FOLDERS[k] for k in a.what))


if __name__ == "__main__":
    main()
