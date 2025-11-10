#!/bin/bash
# Script to initialize git and push to GitHub

echo "=================================="
echo "Files that will be pushed to GitHub:"
echo "=================================="
echo ""
echo "✅ Python Scripts:"
ls -1 *.py 2>/dev/null | sed 's/^/  - /'
echo ""
echo "✅ Configuration:"
ls -1 *.txt *.sh .gitignore 2>/dev/null | sed 's/^/  - /'
echo ""
echo "=================================="
echo ""
echo "❌ Files excluded (in .gitignore):"
echo "  - All .md files (documentation)"
echo "  - models/ directory (trained models)"
echo "  - results/ directory (outputs)"
echo "  - lstm-env/ (virtual environment)"
echo "  - __pycache__/ (Python cache)"
echo "  - All .png, .csv, .log files"
echo ""
echo "=================================="
echo ""
read -p "Initialize git repository? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    git init
    git add .
    echo ""
    echo "Files staged for commit:"
    git status
    echo ""
    read -p "Create commit? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]
    then
        git commit -m "Initial commit: Sentiment analysis comparison project"
        echo ""
        echo "✅ Commit created!"
        echo ""
        echo "Next steps:"
        echo "1. Create a repository on GitHub"
        echo "2. Run: git remote add origin <your-repo-url>"
        echo "3. Run: git push -u origin main"
    fi
fi
