Arduino Uno full-board PCB defect dataset (real board design, synthetic defects)

Board  : Arduino Uno Rev3, top copper, photographed after etching (copper tracks on FR4 board, no solder mask yet)
Source : KiCad recreation of the Uno by sabogalc (github.com/sabogalc/KiCad-Arduino-Boards, WTFPL)
Size   : 2118 x 1661 px, 30 pixels per mm

USED BY THE APP
  reference.png            golden copper map from the design file (black = copper, white = board/holes).
                           This is what real inspection machines compare against.
  test_01..20.jpg          COLOUR photos of boards to inspect (what the user uploads).
                           Slightly rotated (up to 3 deg), shifted, scaled, unevenly lit, noisy.
                           3 boards are good (should PASS); 17 have 4-10 defects.
  golden_board_photo.jpg   colour photo of the perfect board (optional, for photo-vs-photo comparison)

ONLY FOR GRADING / CHECKING (the app never reads these)
  test_XX.txt              answers: x1 y1 x2 y2 type   (DeepPCB format)
                           type: 1 open, 2 short, 3 mousebite, 4 spur, 5 spurious copper, 6 pin-hole
  annotations.csv          all answers in one table
  preview_board.jpg / preview_defects.jpg   pictures of the answers, for you to look at

ONLY TO MAKE MORE DATA
  make_defects.py + render_uno.py     python make_defects.py "Arduino UNO.kicad_pcb"

First pipeline step for colour uploads: convert to LAB, take the a* channel (copper is redder than the board),
Otsu threshold -> black/white copper map. Tested: 99.5% pixel agreement with reference.png on the golden photo.
