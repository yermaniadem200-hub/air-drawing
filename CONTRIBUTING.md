# Contributing

## Development Setup

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Making Changes

1. Create a focused branch.
2. Keep changes limited to one feature or fix.
3. Test the application with the webcam.
4. Add or update documentation when behavior changes.
5. Submit a pull request with a clear description and screenshots or a short
   video when useful.

## Pull Request Checklist

- The application starts without an unexpected error.
- The changed gestures or controls work correctly.
- No virtual environment or generated image files are included.
- Dependencies and documentation remain consistent.
