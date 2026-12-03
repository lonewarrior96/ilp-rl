# Records docs/demo.gif. From the repo root, with clingo installed:
#   vhs docs/demo/demo.tape
Output docs/demo.gif
Require python3

Set Shell bash
Set FontSize 14
Set Width 1000
Set Height 660
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 30ms
Set Framerate 10

Hide
Type "[ -x .venv/bin/python ] && export PATH=$PWD/.venv/bin:$PATH; export PS1='$ ' && clear"
Enter
Sleep 500ms
Show

Type "python docs/demo/maze_demo.py --env Maze15x15 --episodes 20"
Sleep 500ms
Enter
Wait+Screen /Plan/
Sleep 10s
