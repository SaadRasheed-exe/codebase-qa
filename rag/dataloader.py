import os, io
import zipfile
import requests
from github import Github

def download_repo(repo_name: str, destination: str = "./repos") -> None:
    """
    Download a GitHub repository as a zipball and extract it locally.
    
    Args:
        repo_name: Repository name in format "owner/repo"
        destination: Directory where to extract the repository
    """
    g = Github()
    repo = g.get_repo(repo_name)
    zip_url = repo.get_archive_link("zipball", ref="main")
    response = requests.get(zip_url)
    
    if response.status_code == 200:
        destination_path = os.path.join(destination, repo_name.split("/")[0], repo_name.split("/")[1])
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(destination_path)
        
        print(f"Repository '{repo_name}' downloaded and extracted to '{destination_path}'")
    else:
        print(f"Failed to download repository '{repo_name}'. Status code: {response.status_code}")