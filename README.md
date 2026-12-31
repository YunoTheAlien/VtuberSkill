# VtuberSkill

Something to use with claude opus 5.6, took 2.5 days and gpt for image gen for my own character.

![Example figure: turned left, front, turned right, its parts, and a mood on the preview page](docs/example.png)

A skill for [Claude Code](https://claude.com/claude-code). It turns drawings of your own character (OC) into a layered, moving VTuber model:

1. every part is cut out and completed as one layer: hair locks, eyes, mouth, neck, clothes, tail,
2. a preview page (one HTML file) shows how the model moves, so you can say what looks wrong,
3. the finished model is exported as a Live2D folder for VTube Studio, with physics, expressions and hotkeys.

This is the process, not a character. No artwork, clips or models of anybody's OC are inside. The figure in the picture is a simple invented one for testing.

## What to bring

1. **Pictures of your OC.** One finished front picture, full body, on a plain background. Better: also both sides (turned about 45 degrees) and the back.
2. **An image service.** People may need another service to generate images of hair or items for the full body, but Claude can finish it off. **It is highly suggested to use GPT for images and Claude for everything else.** Claude writes the
   input pictures and the prompts, you run them in GPT and save the results in the same folder, Claude fits them into the model.
3. **Training videos.** It is best to provide training videos of what you want to replicate in terms of overall performance, faces and other items, so Claude can use that data to figure out the best way to get the final results.
   Referencing is fine. The videos are looked at and measured; no AI model is trained on them.
4. **Your own items.** Provide the items you wish to reference or use yourself. Videos and images of somebody else's character would muddle up yours, that is why none are included.

It also starts with a single front picture. Everything the picture does not show is invented then.

Height, head size and head shape do not matter: they are read from your own picture, and the model is checked against the references you bring, not against somebody else's character.

## Install

1. Download `oc-vtuber-rebuild-v1.0.0.zip` from the releases, or clone this repository.
2. Copy the folder `oc-vtuber-rebuild` into your Claude skills folder:
   a. for all projects: `~/.claude/skills/` (Windows: `C:\Users\<you>\.claude\skills\`),
   b. for one project: `.claude/skills/` inside the project.
3. Install Python 3.10 or newer and the packages, best in an own environment: `pip install -r oc-vtuber-rebuild/requirements.txt`
4. Test it (one to two minutes, draws and builds a small figure): `python oc-vtuber-rebuild/scripts/selftest.py <new empty folder>`

VTube Studio is needed only to check the exported file and to wear the model.

## Start

Put your pictures and clips into a folder, open Claude Code there and say what you want, for example:

> Make a VTuber model out of this character. front.png is the front, left.png and right.png are the sides, back.png is the back. The videos in clips show how I want the face, the talking and the hair to move. I can make images with GPT when you need some.

What happens then:

1. Claude reads the proportions from your picture (height, head, face, joints), shows them as lines on the drawing, and asks for what is missing.
2. It builds in a fixed order, the simple moving base first, and shows a first preview page early. Frames of your videos are laid over the model to check that it moves like them. You say what looks off, a numbered new page follows. This is the part that takes time.
3. It writes requests for missing hair and items. You make them with GPT and put them back.
4. When the page looks right, you get the Live2D folder as a zip and put it into the VTube Studio model folder.
5. You calibrate it with your camera. A small local page measures how your camera reads your face (ten short poses), lets you adjust by eye ("eyes open wider", "calmer"), and then checks what the model really does in VTube Studio: eyes fully open and shut, mouth in small steps, head
   straight, hair swinging. You hand the saved file to Claude, and it is written into the model.

Say what looks wrong in your own words, with screenshots if possible ("this lock ends in a cut", "the neck pops out when I turn quickly"). Say also what is good, so that it stays as it is.

## What is inside

| chapter | about |
|---|---|
| [SKILL.md](skills/oc-vtuber-rebuild/SKILL.md) | the way from the drawing to the model, rules, typical faults |
| [Fast start](skills/oc-vtuber-rebuild/references/fast-start.md) | reading proportions, checking against your reference, order of the build |
| [Hair, step by step](skills/oc-vtuber-rebuild/references/hair-step-by-step.md) | how the hair was learned: what failed, what fixed it, order of work |
| [Working together](skills/oc-vtuber-rebuild/references/working-together.md) | how to keep things consistent and parts reacting to each other |
| [Pipeline to VTube Studio](skills/oc-vtuber-rebuild/references/vtube-studio.md) | export, installing, calibrating you and the model, updates, when something is wrong |
| [Intake](skills/oc-vtuber-rebuild/references/intake.md) | what to ask for, image requests, a new character |
| [Training videos](skills/oc-vtuber-rebuild/references/clips.md) | which clips help and what is taken from them |
| [other references](skills/oc-vtuber-rebuild/references) | cutting, side views, face and talking, body, rig, checks, Live2D facts, safety |

`scripts/` holds the tools (Python), `assets/` the preview page, the camera page, default expressions and physics, the starting numbers of the base rig, and the example figure. The starting numbers (`assets/motion/template.json`) were
measured once on a finished model and tell how a lid closes or lips part; they contain no picture, and your own drawing replaces the shapes.

## Good to know

1. Expect rounds of feedback, not one prompt. A detailed character takes days, a simple one much less.
2. Made and tested with Claude Opus 5.6 on Windows 10. The export was opened with the Live2D Core 5 that VTube Studio brings along and worn with a webcam. Mac and Linux are not tested.
3. The Live2D files are written by the skill itself, without the Cubism Editor. There is no `.cmo3` project file. The exporter is unofficial, so a future version of VTube Studio may need an update here.
4. Parts that no picture shows are invented. Claude names them in its report.
5. Only use art and videos you are allowed to use.

## Privacy and safety

1. The scripts send nothing out. Only the page "Camera fit" opens a connection, to VTube Studio on your own computer, after you press Connect and allow it there. It reads numbers, no camera picture.
2. Claude itself looks at your pictures and at frames of your videos, as with every file it opens. Pictures you give to GPT go to OpenAI. Do not hand over what should stay private.
3. The VTube Studio installation is only read (its Live2D Core opens the finished file as a check). You install the model yourself.
4. Treat any skill as possibly malicious and check through it first, this one too. All of it is readable text; [safety.md](skills/oc-vtuber-rebuild/references/safety.md) has a checklist.

## License

MIT, see [LICENSE](LICENSE). Your character and the models you make stay yours.

Not affiliated with Live2D Inc., DenchiSoft (VTube Studio), Anthropic or OpenAI. The Live2D Cubism Core is not included.
