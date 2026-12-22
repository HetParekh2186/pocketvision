# Golden images

Put ~30 hard cases here (`<case>.jpg`): glass, mirrors, dark rooms, stairs, motion blur, a person
filling the frame. Then:

    pv golden configs/default.yaml --ckpt runs/student/student.pt --update   # record expected outputs
    pv golden configs/default.yaml --ckpt <new checkpoint>                   # fails on drift

Images are not committed by default (see .gitignore); commit them if their licence allows.
