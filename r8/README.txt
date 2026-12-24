PART 107 SITE, REVISION 8: THE RTX 5090 RENDER JOB
====================================================

What this is
------------
Everything in this folder was built and proofed in the cloud first. Your PC only runs the same scripts again at full
size and full samples, so the finished files drop into a site that already passed its checks. Nothing here touches the
live site: this is the renders-r8 branch, and the site only publishes from the rebuild branch.

One script does everything: r8\run.py. It runs in three stages, and each one stops with a plain message if something
is not right, before any long work starts.


The commands (Windows, cmd)
---------------------------
    mkdir C:\p107-r8 && cd /d C:\p107-r8
    git clone --depth 1 --single-branch --branch renders-r8 https://github.com/vestr3/Part107FAA.git repo
    set BL="C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
    %BL% -b --factory-startup -P repo\r8\run.py -- --stage preflight --push --skip stills
    %BL% -b --factory-startup -P repo\r8\run.py -- --stage proof --skip stills
    %BL% -b --factory-startup -P repo\r8\run.py -- --stage final --push --skip stills

This first run renders everything except the hero stills. The stills come in a second, shorter run (about 20 to 35
minutes) after the finished kit is in the site, because they are pictures of the finished scenes. Their inputs are
added to this branch then, with the same commands and --only stills in place of --skip stills.

If Blender is somewhere else, this finds it:   where /r "C:\Program Files" blender.exe
Run the commands from C:\p107-r8. The work folder is C:\p107-r8\work (the EXR masters stay there and are never
pushed). To use another drive add  --work D:\p107-work  to every command.


What each stage prints
----------------------
1. preflight (about 2 minutes)
   [r8] Blender 5.2.x ...                      must be 5.2 (the cloud proofs were made with 5.2.5 LTS)
   [r8] OptiX on: NVIDIA GeForce RTX 5090      only the 5090 is used, every other device is switched off
   [r8] script hashes: N files match           the scripts are exactly the ones the cloud proofed
   [r8] video memory: NNNNN MiB free           needs 12 GB free; if another render (the CDL one) holds the card it
                                               waits, checks every 60 s, and gives up after 30 minutes
   [r8] disk: NNN GB free                      needs 5 GB
   [r8] inputs study / stills: ... checked     the packed inputs in r8\inputs are joined and checked by SHA256
   [r8] git push --dry-run ... works           (with --push) proves the finished renders can be pushed home
   [r8] calibration: ... megapixel-samples a second, then a projected time for every item and the total
   [r8] preflight passed

2. proof (cloud proof settings: 48 samples, quarter size)
   For every item: "ok in N min", then "fingerprints equal, N frames, worst mean difference 0.00xx".
   It ends with "proof passed". If the geometry differs from the cloud or any frame's mean colour is more than 0.015
   away from the cloud's, it ends with "PROOF FAIL" lines and "do not start the final stage": stop there and send
   work\proof\proof_result.json and the work\proof\logs folder back.

3. final (the long one: plan about 1 h 50 min alone, up to 4 h if another render shares the card)
   Group by group (study, ground, tiles, kit, stills), one Blender process per item:
   "ITEM: start", "ITEM: ok in N min", "ITEM: done, N files (N MiB) in r8/out/ITEM", and with --push
   "push GROUP: pushed to renders-r8" after each group, so finished work is safe even if a later item fails.
   A failed item is retried once at the end. It ends with "final stage complete".
   Every finished item writes repo\r8\done\ITEM.json: a parameter hash, the SHA256 of every output file, seconds and
   peak memory. If the PC crashes, reboots, or you stop it, run the same final command again: finished items are
   skipped (their done file and output hashes still match) and only the rest is rendered.


If preflight fails
------------------
- "needs Blender 5.2.x": install Blender 5.2 LTS (a download and install: ask first), or point BL at it.
- "no OptiX device named RTX 5090": update the NVIDIA Studio or Game Ready driver, then run preflight again.
- "script hashes differ": the clone is not the proofed one. Delete C:\p107-r8\repo and clone again.
- "only N MiB of video memory free after 30 minutes": another render holds the card. Let it finish, then rerun.
- "N GB free": free some disk space or add --work on another drive.
- "input part ... does not match": the clone is damaged. Clone again.
- "git push --dry-run failed": the PC cannot push to the repo. Run final without --push; when it is done, upload the
  folders repo\r8\out and repo\r8\done through GitHub in Chrome instead (every file is under the 25 MB browser limit
  except where done\ITEM.json says otherwise).
Nothing is lost by stopping: rerun any stage as often as needed.


What goes back, and what stays
------------------------------
Pushed to renders-r8: r8\out\ITEM\ (glb files, 16 bit PNG bakes, lossless 8 bit WebP colour plates and backdrops, the
night light EXRs and the still EXR masters the cloud needs) and r8\done\ITEM.json.
Stays on the PC: C:\p107-r8\work (all EXR masters, logs). Keep it until the round is published; KTX2 textures can be
made from those masters later without rendering again.
The cloud then encodes the delivery files, runs the final checks (G9) and publishes by the usual route.


Cloud only (never needed on the PC)
-----------------------------------
--cpu --threads N  run on the CPU (cloud tests)            --samples N  smoke test of the final stage
--stage proof --record  write the cloud proof numbers into expected.json
--stage pack  rebuild r8\inputs from the cloud folders     --stage hashes  rewrite the script hashes only
--only ITEM[,ITEM] / --skip ITEM[,ITEM] work on every stage.
