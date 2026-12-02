# Guide for contributors

Contributions are welcome: bug reports, fixes, new features, tests, and documentation. This section explains how to set up a working copy of StirMix.jl and how to propose a change.

- [Version control](git.md): fork the repository, keep it in sync, and open a pull request.
- [Contributing to the code](code.md): install the package for development, run the tests, and follow the code style.
- [Contributing to the documentation](docs.md): edit docstrings and pages, and build and check the documentation locally.
- [Reporting issues](issues.md): report a bug or request a feature.

Every change goes through a pull request against `main`. A pull request runs three checks on GitHub:

| Workflow | What it checks |
|:--|:--|
| CI | the test suite, on Julia 1.10 and 1.11 |
| Format | the code formatting (JuliaFormatter) |
| Documentation | that the documentation builds |

Run the same checks locally before you push. The pages below show how.
