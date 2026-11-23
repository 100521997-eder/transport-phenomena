# transport-phenomena

## Video analysis

Run the timecourse mode with the video time of injection:

```bash
python diffusion_analysis.py --injection-time 5
```

For spatial profiles, provide at least three times in seconds after injection and the dish diameter:

```bash
python diffusion_analysis.py --mode profile --injection-time 5 --dish-diameter 9 --times 0 2 4
```

Selections are made on the final analyzed frame and reused from `diffusion_analysis_selections.json`. Each mode saves a CSV and a PNG using different default filenames; pass `--output` to choose another CSV name.

Compare cold- and warm-water timecourse CSVs (with `time_s`, `Im`, `Ir` and `C` columns):

```bash
python compare_timecourses.py concentration_timecourse.csv warm_timecourse.csv comparison.png
```

Replace the input names with your actual CSV filenames (or paths); both files must exist.

