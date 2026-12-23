import re
from typing import Any, Dict, List, Optional
import httpx

GITHUB_REGEX = re.compile(r"github\.com/([a-zA-Z0-9-]+)", re.IGNORECASE)
IGNORED_PATHS = {"features", "topics", "explore", "login", "orgs", "settings", "about"}


def extract_github_username(text: str) -> Optional[str]:
    """Extract the first valid GitHub username from resume text."""
    for match in GITHUB_REGEX.finditer(text or ""):
        username = match.group(1).strip()
        if username.lower() not in IGNORED_PATHS:
            return username
    return None


async def fetch_github_profile(username: str) -> Dict[str, Any]:
    """Fetch public profile and top non-fork repositories from the GitHub REST API."""
    headers = {"Accept": "application/vnd.github+json"}
    async with httpx.AsyncClient(timeout=8.0) as client:
        user_resp = await client.get(f"https://api.github.com/users/{username}", headers=headers)
        if user_resp.status_code != 200:
            return {"found": False, "username": username, "error": f"HTTP {user_resp.status_code}"}

        user_data = user_resp.json()
        repos_resp = await client.get(
            f"https://api.github.com/users/{username}/repos?sort=updated&per_page=10",
            headers=headers,
        )
        repos = repos_resp.json() if repos_resp.status_code == 200 else []

        top_repos: List[Dict[str, Any]] = [
            {
                "name": r.get("name"),
                "description": r.get("description") or "No description",
                "language": r.get("language") or "Unknown",
                "stars": r.get("stargazers_count", 0),
                "url": r.get("html_url"),
            }
            for r in repos
            if not r.get("fork")
        ][:5]

        return {
            "found": True,
            "username": username,
            "name": user_data.get("name") or username,
            "profile_url": user_data.get("html_url"),
            "public_repos": user_data.get("public_repos", 0),
            "followers": user_data.get("followers", 0),
            "top_repos": top_repos,
        }
