# Version control

StirMix.jl is developed on GitHub at [github.com/Mikejmnez/StirMix.jl](https://github.com/Mikejmnez/StirMix.jl). You need [git](https://git-scm.com) and a GitHub account.

1. Fork the repository: on its GitHub page, click **Fork**. If you already have a fork, sync it with the upstream repository (**Sync fork** on your fork's page).

2. Tell git who you are, if you have not done so on this machine:

   ```
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```

3. Clone your fork and add the original repository as `upstream`:

   ```
   git clone https://github.com/<your_username>/StirMix.jl.git
   cd StirMix.jl
   git remote add upstream https://github.com/Mikejmnez/StirMix.jl.git
   git fetch upstream
   ```

4. Start every change from an up-to-date `main`, on a new branch:

   ```
   git checkout main
   git pull upstream main
   git checkout -b <name_of_branch>
   ```

5. Make your changes, then commit them:

   ```
   git add <files>
   git commit -m "Short description of the change"
   ```

6. Push the branch to your fork:

   ```
   git push --set-upstream origin <name_of_branch>
   ```

7. On GitHub, open a pull request from your branch to `Mikejmnez/StirMix.jl:main`. Describe what the change does and why, and link the issue it addresses, if any. The checks listed in the [Guide for contributors](index.md) then run on the pull request.
