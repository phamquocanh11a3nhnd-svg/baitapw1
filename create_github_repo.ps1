# PowerShell script to initialize Git and push code to GitHub.
# Run this after installing Git and GitHub CLI (optional).

# Initialize git if not already initialized
if (-not (Test-Path .git)) {
    git init
}

git add .
git commit -m "Add Data Science and AI accounting project"

# Replace these with your actual GitHub user and repository name.
$githubUser = "<your-github-username>"
$repoName = "<your-repo-name>"
$remoteUrl = "https://github.com/$githubUser/$repoName.git"

# Add remote if not already present
if (-not (git remote | Select-String origin)) {
    git remote add origin $remoteUrl
}

git branch -M main

git push -u origin main

# If you want to create a repo from CLI using gh:
# gh auth login
# gh repo create $repoName --public --source . --remote origin --push
