# Employee Attendance Tracker (SQLite Version)

This version stores attendance in an **SQLite database (attendance.db)** instead of CSV.

## How to Run
1. Create a Python virtual environment and install dependencies:
   ```bash
   pip install opencv-contrib-python numpy pandas
   ```
2. Capture faces:
   ```bash
   python capture_faces.py --name "Alice"
   ```
3. Train the model:
   ```bash
   python train_model.py
   ```
4. Run recognition and record attendance to SQLite:
   ```bash
   python recognize_and_attendance.py
   ```

