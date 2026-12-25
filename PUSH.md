# How to publish this repository

1. Create a new **private** repository on GitHub with exactly this name:
   `carvision-3-cnn-efficientnet`
   Do not tick "Add a README" and do not add a .gitignore; both are already here.
2. Open a terminal in this folder.
3. Run these commands one by one:

```
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/carvision-3-cnn-efficientnet.git
git push -u origin main
```

4. Send the repository link to Hassan.

If git asks for credentials, use a personal access token as the password, not
your GitHub password.
