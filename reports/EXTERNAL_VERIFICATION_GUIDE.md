# Independent External Verification & Replication Guide (`E19`)

No private files, API keys, cloud accounts, or paid GPUs are required to verify `SONAPSE-SUPERMIX-AION`.

## Windows PowerShell Verification Sequence
```powershell
python -m pip install -e . --no-deps --no-build-isolation
python -m aion doctor
python -m aion sources audit
python -m aion verify
python -m aion reproduce --baseline all
python -m aion train --profile smoke
python -m aion benchmark --experiment E01 --profile smoke
python -m aion benchmark --experiment E03
python -m aion evaluate --profile pilot
python -m aion compress --target nano
python -m aion runtime verify
python -m aion distributed plan
python -m aion report generate
python -m aion serve --self-test
python -m pytest
```

## Linux Bash Verification Sequence
```bash
python3 -m pip install -e . --no-deps --no-build-isolation
python3 -m aion doctor
python3 -m aion sources audit
python3 -m aion verify
python3 -m aion reproduce --baseline all
python3 -m aion train --profile smoke
python3 -m aion benchmark --experiment E01 --profile smoke
python3 -m aion benchmark --experiment E03
python3 -m aion evaluate --profile pilot
python3 -m aion compress --target nano
gcc -std=c99 -O2 runtimes/c99/aion_pico_runtime.c runtimes/c99/aion_pico_cli.c -o runtimes/c99/aion_pico_cli -lm
./runtimes/c99/aion_pico_cli selftest models/upstream_baselines/ascent_core28_5k.pico
python3 -m aion runtime verify
python3 -m aion distributed plan
python3 -m aion report generate
python3 -m aion serve --self-test
python3 -m pytest
```
