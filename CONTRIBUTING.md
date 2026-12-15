# Contributing

Results from other Macs, bug fixes, better onset detection and defense measurements are welcome.

## Rules

- **License.** By opening a pull request you agree that your contribution is licensed under the project's
  [MIT license](LICENSE), and you confirm that you wrote it or have the right to submit it. Do not paste code
  from projects whose license is not compatible with MIT, and say where borrowed code comes from.
- **No personal data.** Never attach recordings, `keys.csv` files, `data/` folders or anything else that
  holds what a person typed. Share numbers and the output of `bin/kt-imu --probe` only.
- **Only your own typing.** Results must come from your own typing on a Mac you own or are authorized to
  test, as set out in [DISCLAIMER.md](DISCLAIMER.md).
- **Scope.** Pull requests that add hiding from the user, persistence, remote collection or upload of
  recordings, or pre-trained models meant to read someone who did not train them, will be closed.
- **Security problems in keytremor itself** go through [SECURITY.md](SECURITY.md), not a public issue.

## Checks

```bash
make venv helpers
.venv/bin/pytest
```
