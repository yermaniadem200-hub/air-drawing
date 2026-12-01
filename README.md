# Air Canvas

Air Canvas is a webcam-based virtual drawing application built with Python,
OpenCV, and MediaPipe. Draw in the air with hand gestures, switch neon colors,
erase strokes, clear the canvas, recognize letters, and save your drawing.

## Author

**Adem Amin Armani**

AI and Robotics Master's student at ISET Bizerte, Tunisia.

This project was created for learning and for fun.

## Features

- Real-time webcam hand tracking
- Hand-controlled freehand drawing
- Neon drawing and glow effects
- Multiple drawing colors
- Eraser and clear-canvas gestures
- Letter recognition mode
- Optional FPS counter
- Save the current drawing as a PNG image

## Screenshots

### Drawing

![Air Canvas drawing with hand tracking](assets/screenshots/drawing.png)

### Changing colors

![Air Canvas showing a color change](assets/screenshots/color-change.png)

### Clearing the canvas

![Air Canvas after the canvas has been cleared](assets/screenshots/clear-canvas.png)

## Requirements

- Windows 10 or Windows 11
- Python 3.12
- A webcam
- Webcam permissions enabled

## Installation

Clone the repository:

```powershell
git clone https://github.com/yermaniadem200-hub/air-canvas.git
cd air-canvas
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Run

```powershell
python letters.py
```

## Gesture Controls

| Gesture | Action |
|---|---|
| Index finger only | Draw |
| Index and middle fingers | Move |
| Index, middle, and ring fingers | Change color |
| Pinky only | Erase |
| Open hand | Clear the canvas |

## Keyboard Controls

| Key | Action |
|---|---|
| `Q` | Quit |
| `C` | Clear the canvas |
| `L` | Toggle letter recognition mode |
| `F` | Toggle the FPS counter |
| `S` | Save `drawing.png` |

## Project Structure

```text
air-canvas/
|-- letters.py
|-- requirements.txt
|-- README.md
|-- assets/
|   `-- screenshots/
|-- LICENSE
`-- .gitignore
```

## Troubleshooting

### The webcam cannot open

- Close applications that are currently using the camera.
- Check Windows camera privacy settings.
- Confirm that the correct camera is available to the system.

### MediaPipe or OpenCV fails to install

- Confirm that Python 3.12 is being used.
- Upgrade pip and reinstall the dependencies:

```powershell
python -m pip install --upgrade pip
pip install --force-reinstall -r requirements.txt
```

### The drawing is delayed

- Improve lighting and keep the hand clearly visible.
- Lower the camera frame size in `letters.py` if needed.
- Close other applications that use CPU or GPU resources.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
