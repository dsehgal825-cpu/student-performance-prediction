import os
import hmac
import sqlite3
import logging
from io import BytesIO
from datetime import datetime
from functools import wraps
from contextlib import contextmanager

import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from dotenv import load_dotenv

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE = os.path.join(BASE_DIR, "edupredict.db")
MODEL_PATH = os.path.join(
    BASE_DIR, "model", "student_model.pkl"
)

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)

app = Flask(__name__)

app.secret_key = os.getenv(
    "SECRET_KEY",
    "edupredict-development-key-change-this"
)

app.config["DATABASE"] = DATABASE

ADMIN_EMAIL = os.getenv(
    "ADMIN_EMAIL", "admin@gmail.com"
)

ADMIN_PASSWORD = os.getenv(
    "ADMIN_PASSWORD", "admin123"
)

logging.basicConfig(level=logging.INFO)


# =====================================================
# 2. DATABASE CONNECTION
# =====================================================

@contextmanager
def get_db():

    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# =====================================================
# 3. DATABASE INITIALIZATION
# =====================================================

def create_table():

    with get_db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                study_hours REAL NOT NULL,
                attendance REAL NOT NULL,
                previous_marks REAL NOT NULL,
                predicted_marks REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(student_id)
                REFERENCES students(id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_predictions_student
            ON predictions(student_id)
        """)


# Gunicorn imports app.py, so initialize tables here too.
# IF NOT EXISTS keeps existing tables and their data safe.
create_table()


# =====================================================
# 4. MODEL LOADING
# =====================================================

def load_model():

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            "Model file not found. Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise ValueError(
            "Invalid prediction model."
        )

    expected = getattr(
        model, "n_features_in_", 3
    )

    if int(expected) != 3:
        raise ValueError(
            f"Model expects {expected} features, but 3 were supplied."
        )

    return model


# =====================================================
# 5. LOGIN DECORATORS
# =====================================================

def student_login_required(function):

    @wraps(function)
    def decorated(*args, **kwargs):

        if "student_id" not in session:
            flash(
                "Please login first.",
                "warning"
            )
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return decorated


def admin_login_required(function):

    @wraps(function)
    def decorated(*args, **kwargs):

        if not session.get("admin_logged_in"):
            flash(
                "Admin login required.",
                "warning"
            )
            return redirect(url_for("admin_login"))

        return function(*args, **kwargs)

    return decorated


# =====================================================
# 6. HOME
# =====================================================

@app.route("/")
def index():

    return render_template("index.html")


# =====================================================
# 7. REGISTER
# =====================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or not password:
            flash(
                "Please fill all fields.",
                "danger"
            )
            return redirect(url_for("register"))

        if len(password) < 8:
            flash(
                "Password must be at least 8 characters.",
                "danger"
            )
            return redirect(url_for("register"))

        try:

            with get_db() as conn:

                conn.execute("""
                    INSERT INTO students
                    (name, email, password)
                    VALUES (?, ?, ?)
                """, (
                    name,
                    email,
                    generate_password_hash(password)
                ))

            flash(
                "Registration successful. Please login.",
                "success"
            )

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash(
                "Email already registered.",
                "danger"
            )

        except Exception:

            app.logger.exception(
                "Registration error"
            )

            flash(
                "Registration failed. Check terminal.",
                "danger"
            )

    return render_template("register.html")


# =====================================================
# 8. LOGIN
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        try:

            with get_db() as conn:

                student = conn.execute("""
                    SELECT *
                    FROM students
                    WHERE email = ?
                """, (email,)).fetchone()

            if student and check_password_hash(
                student["password"], password
            ):

                session.clear()

                session["student_id"] = student["id"]
                session["student_name"] = student["name"]

                flash(
                    "Login successful.",
                    "success"
                )

                return redirect(url_for("dashboard"))

            flash(
                "Invalid email or password.",
                "danger"
            )

        except Exception:

            app.logger.exception("Login error")

            flash(
                "Login failed. Check terminal.",
                "danger"
            )

    return render_template("login.html")


# =====================================================
# 9. DASHBOARD
# =====================================================

@app.route("/dashboard")
@student_login_required
def dashboard():

    return render_template("dashboard.html")


# =====================================================
# 10. PROFILE
# =====================================================

@app.route("/profile")
@student_login_required
def profile():

    with get_db() as conn:

        student = conn.execute("""
            SELECT id, name, email
            FROM students
            WHERE id = ?
        """, (session["student_id"],)).fetchone()

    if student is None:

        session.clear()

        flash(
            "Account not found.",
            "warning"
        )

        return redirect(url_for("login"))

    return render_template(
        "profile.html",
        student=student
    )


# =====================================================
# 11. EDIT PROFILE
# =====================================================

@app.route("/edit-profile", methods=["GET", "POST"])
@student_login_required
def edit_profile():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        if not name or not email:

            flash(
                "Please fill all fields.",
                "danger"
            )

            return redirect(url_for("edit_profile"))

        try:

            with get_db() as conn:

                conn.execute("""
                    UPDATE students
                    SET name = ?, email = ?
                    WHERE id = ?
                """, (
                    name,
                    email,
                    session["student_id"]
                ))

            session["student_name"] = name

            flash(
                "Profile updated successfully.",
                "success"
            )

            return redirect(url_for("profile"))

        except sqlite3.IntegrityError:

            flash(
                "Email already exists.",
                "danger"
            )

        except Exception:

            app.logger.exception(
                "Profile update error"
            )

            flash(
                "Profile update failed.",
                "danger"
            )

    with get_db() as conn:

        student = conn.execute("""
            SELECT *
            FROM students
            WHERE id = ?
        """, (session["student_id"],)).fetchone()

    if student is None:
        return redirect(url_for("login"))

    return render_template(
        "edit_profile.html",
        student=student
    )
    # =====================================================
# 12. PERFORMANCE PREDICTION
# =====================================================

@app.route("/prediction", methods=["GET", "POST"])
@student_login_required
def prediction():

    app.logger.info(
        "PREDICTION ROUTE CALLED: method=%s",
        request.method
    )

    if request.method == "GET":
        return render_template("prediction.html")

    stage = "Reading form inputs"

    try:

        study_hours = float(
            request.form.get("study_hours", "")
        )

        attendance = float(
            request.form.get("attendance", "")
        )

        previous_marks = float(
            request.form.get("previous_marks", "")
        )

        values = [
            study_hours,
            attendance,
            previous_marks
        ]

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Please enter valid numbers."
            )

        if not 0 <= study_hours <= 24:
            raise ValueError(
                "Study hours must be between 0 and 24."
            )

        if not 0 <= attendance <= 100:
            raise ValueError(
                "Attendance must be between 0 and 100."
            )

        if not 0 <= previous_marks <= 100:
            raise ValueError(
                "Previous marks must be between 0 and 100."
            )

        stage = "Loading model"

        model = load_model()

        stage = "Generating prediction"

        features = np.array([[
            study_hours,
            attendance,
            previous_marks
        ]], dtype=float)

        prediction_result = model.predict(features)

        if len(prediction_result) == 0:
            raise ValueError(
                "Model returned no prediction."
            )

        predicted_marks = float(
            prediction_result[0]
        )

        if not np.isfinite(predicted_marks):
            raise ValueError(
                "Model returned an invalid value."
            )

        predicted_marks = round(
            max(0.0, min(100.0, predicted_marks)),
            2
        )

        stage = "Saving prediction"

        created_at = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        with get_db() as conn:

            cursor = conn.execute("""
                INSERT INTO predictions (
                    student_id,
                    study_hours,
                    attendance,
                    previous_marks,
                    predicted_marks,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session["student_id"],
                study_hours,
                attendance,
                previous_marks,
                predicted_marks,
                created_at
            ))

            prediction_id = cursor.lastrowid

        session["last_prediction_id"] = prediction_id

        app.logger.info(
            "Prediction saved successfully: %s",
            prediction_id
        )

        return render_template(
            "result.html",
            predicted_marks=predicted_marks,
            study_hours=study_hours,
            attendance=attendance,
            previous_marks=previous_marks,
            prediction_id=prediction_id,
            created_at=created_at
        )

    except Exception as error:

        app.logger.exception(
            "Prediction failed at stage: %s",
            stage
        )

        flash(
            f"Prediction error at {stage}: "
            f"{type(error).__name__}: {error}",
            "danger"
        )

        return redirect(url_for("prediction"))


# =====================================================
# 13. HISTORY
# =====================================================

@app.route("/history")
@student_login_required
def history():

    with get_db() as conn:

        records = conn.execute("""
            SELECT *
            FROM predictions
            WHERE student_id = ?
            ORDER BY id DESC
        """, (session["student_id"],)).fetchall()

    return render_template(
        "history.html",
        records=records
    )


# =====================================================
# 14. ANALYTICS
# =====================================================

@app.route("/analytics")
@student_login_required
def analytics():

    with get_db() as conn:

        stats = conn.execute("""
            SELECT
                COUNT(*) AS total_predictions,
                AVG(predicted_marks) AS average_marks,
                MAX(predicted_marks) AS highest_marks,
                MIN(predicted_marks) AS lowest_marks
            FROM predictions
            WHERE student_id = ?
        """, (session["student_id"],)).fetchone()

        records = conn.execute("""
            SELECT *
            FROM predictions
            WHERE student_id = ?
            ORDER BY id ASC
        """, (session["student_id"],)).fetchall()

    return render_template(
        "analytics.html",
        total_predictions=stats["total_predictions"] or 0,
        average_marks=round(stats["average_marks"] or 0, 2),
        highest_marks=round(stats["highest_marks"] or 0, 2),
        lowest_marks=round(stats["lowest_marks"] or 0, 2),
        latest=records[-1] if records else None,
        chart_labels=[r["created_at"] for r in records],
        predicted_marks_data=[
            r["predicted_marks"] for r in records
        ],
        previous_marks_data=[
            r["previous_marks"] for r in records
        ],
        study_hours_data=[
            r["study_hours"] for r in records
        ],
        attendance_data=[
            r["attendance"] for r in records
        ],
        records=records
    )


# =====================================================
# 15. PDF GENERATOR
# =====================================================

def generate_pdf_report(record):

    output = BytesIO()

    pdf = SimpleDocTemplate(
        output,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "EduTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#173B75"),
        alignment=TA_CENTER
    )

    story = [
        Paragraph("EduPredict", title_style),
        Spacer(1, 20),
        Paragraph(
            "Student Performance Prediction Report",
            styles["Heading2"]
        ),
        Spacer(1, 15)
    ]

    data = [
        ["Field", "Details"],
        ["Student", str(record["student_name"])],
        ["Email", str(record["student_email"])],
        ["Study Hours", str(record["study_hours"])],
        ["Attendance", str(record["attendance"])],
        ["Previous Marks", str(record["previous_marks"])],
        ["Predicted Marks", str(record["predicted_marks"])],
        ["Date", str(record["created_at"])]
    ]

    table = Table(
        data,
        colWidths=[150, 300]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#173B75")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(table)

    pdf.build(story)

    output.seek(0)

    return output


# =====================================================
# 16. DOWNLOAD PDF
# =====================================================

@app.route("/download-pdf/<int:prediction_id>")
@student_login_required
def download_pdf(prediction_id):

    try:

        with get_db() as conn:

            record = conn.execute("""
                SELECT
                    p.*,
                    s.name AS student_name,
                    s.email AS student_email
                FROM predictions p
                JOIN students s
                ON p.student_id = s.id
                WHERE p.id = ?
                AND p.student_id = ?
            """, (
                prediction_id,
                session["student_id"]
            )).fetchone()

        if record is None:

            flash(
                "Prediction report not found.",
                "danger"
            )

            return redirect(url_for("history"))

        output = generate_pdf_report(record)

        return send_file(
            output,
            as_attachment=True,
            download_name="EduPredict_Report.pdf",
            mimetype="application/pdf"
        )

    except Exception:

        app.logger.exception("PDF generation failed")

        flash(
            "PDF generation failed.",
            "danger"
        )

        return redirect(url_for("history"))


# =====================================================
# 17. DOWNLOAD LATEST PDF
# =====================================================

@app.route("/download-latest-pdf")
@student_login_required
def download_latest_pdf():

    with get_db() as conn:

        record = conn.execute("""
            SELECT id
            FROM predictions
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT 1
        """, (session["student_id"],)).fetchone()

    if record is None:

        flash(
            "No prediction available.",
            "warning"
        )

        return redirect(url_for("prediction"))

    return redirect(
        url_for(
            "download_pdf",
            prediction_id=record["id"]
        )
    )
    # =====================================================
# 18. LOGOUT
# =====================================================

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "Logged out successfully.",
        "info"
    )

    return redirect(url_for("index"))


# =====================================================
# 19. ADMIN LOGIN
# =====================================================

@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get(
            "password", ""
        )

        email_ok = hmac.compare_digest(
            email,
            ADMIN_EMAIL.lower()
        )

        password_ok = hmac.compare_digest(
            password,
            ADMIN_PASSWORD
        )

        if email_ok and password_ok:

            session.clear()
            session["admin_logged_in"] = True

            flash(
                "Admin login successful.",
                "success"
            )

            return redirect(url_for("admin_dashboard"))

        flash(
            "Invalid admin credentials.",
            "danger"
        )

    return render_template("admin_login.html")


# =====================================================
# 20. ADMIN DASHBOARD
# =====================================================

@app.route("/admin-dashboard")
@admin_login_required
def admin_dashboard():

    with get_db() as conn:

        students = conn.execute("""
            SELECT id, name, email
            FROM students
            ORDER BY id DESC
        """).fetchall()

        predictions = conn.execute("""
            SELECT p.*, s.name, s.email
            FROM predictions p
            JOIN students s ON p.student_id = s.id
            ORDER BY p.id DESC
        """).fetchall()

        total_students = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()[0]

        total_predictions = conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

    return render_template(
        "admin_dashboard.html",
        students=students,
        predictions=predictions,
        total_students=total_students,
        total_predictions=total_predictions
    )


# =====================================================
# 21. ADMIN ANALYTICS
# =====================================================

@app.route("/admin-analytics")
@admin_login_required
def admin_analytics():

    with get_db() as conn:

        records = conn.execute("""
            SELECT predicted_marks, created_at
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

        total_students = conn.execute(
            "SELECT COUNT(*) FROM students"
        ).fetchone()[0]

        total_predictions = conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        average_marks = conn.execute(
            "SELECT AVG(predicted_marks) FROM predictions"
        ).fetchone()[0]

    return render_template(
        "admin_analytics.html",
        records=records,
        total_students=total_students,
        total_predictions=total_predictions,
        average_marks=round(average_marks or 0, 2)
    )


# =====================================================
# 22. EXCEL REPORT
# =====================================================

@app.route("/download-report")
@admin_login_required
def download_report():

    try:

        with get_db() as conn:

            data = pd.read_sql_query("""
                SELECT
                    s.name AS student_name,
                    s.email,
                    p.study_hours,
                    p.attendance,
                    p.previous_marks,
                    p.predicted_marks,
                    p.created_at
                FROM predictions p
                JOIN students s
                ON p.student_id = s.id
                ORDER BY p.id DESC
            """, conn)

        output = BytesIO()

        with pd.ExcelWriter(
            output,
            engine="openpyxl"
        ) as writer:

            data.to_excel(
                writer,
                index=False,
                sheet_name="Student Report"
            )

        output.seek(0)

        return send_file(
            output,
            as_attachment=True,
            download_name="student_performance_report.xlsx",
            mimetype=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )

    except Exception:

        app.logger.exception("Excel report failed")

        flash(
            "Excel report generation failed.",
            "danger"
        )

        return redirect(url_for("admin_dashboard"))


# =====================================================
# 23. ADMIN LOGOUT
# =====================================================

@app.route("/admin-logout")
@admin_login_required
def admin_logout():

    session.clear()

    flash(
        "Admin logged out.",
        "info"
    )

    return redirect(url_for("index"))


# =====================================================
# 24. ERROR HANDLERS
# =====================================================

@app.errorhandler(404)
def page_not_found(error):

    return (
        "<h2>Page not found.</h2>",
        404
    )


@app.errorhandler(500)
def internal_server_error(error):

    app.logger.exception(
        "Internal Server Error"
    )

    return (
        "<h2>Something went wrong. Check terminal.</h2>",
        500
    )


# =====================================================
# 25. START APPLICATION
# =====================================================

if __name__ == "__main__":

    try:

        # Safe to call again because tables use IF NOT EXISTS.
        create_table()

        print("\n" + "=" * 50)
        print("STUDENT PERFORMANCE PREDICTION")
        print("=" * 50)

        print("APP:", __file__)
        print("DATABASE:", DATABASE)
        print("MODEL:", MODEL_PATH)

        print(
            "MODEL FILE:",
            "FOUND" if os.path.isfile(MODEL_PATH)
            else "NOT FOUND"
        )

        print("\nREGISTERED ROUTES:")

        for rule in app.url_map.iter_rules():
            print(rule.endpoint, "->", rule.rule)

        print("\nStarting Flask server...")
        print("http://127.0.0.1:5000")

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=True,
            use_reloader=False
        )

    except Exception:

        app.logger.exception(
            "Application startup failed"
        )
