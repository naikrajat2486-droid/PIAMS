import os
from datetime import datetime, date, timedelta
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, flash, abort, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from ai.damage_detection import compare_damage

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key")
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get("DATABASE_URL", "sqlite:///piams.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
STATUSES = ["Submitted", "Verified", "Assigned", "In Progress", "Under Verification", "Completed", "Rejected"]

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="citizen")
    complaints = db.relationship("Complaint", backref="reporter", lazy=True)

class Asset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    asset_code = db.Column(db.String(30), unique=True, nullable=False)
    name = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(40), nullable=False)
    location = db.Column(db.String(200), nullable=False)
    landmark = db.Column(db.String(200))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    condition = db.Column(db.String(20), default="Good")
    installation_date = db.Column(db.Date)
    last_inspection_date = db.Column(db.Date)
    qr_filename = db.Column(db.String(255))

class Complaint(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    asset_id = db.Column(db.Integer, db.ForeignKey("asset.id"))
    category = db.Column(db.String(40), nullable=False)
    description = db.Column(db.Text, nullable=False)
    location = db.Column(db.String(200), nullable=False)
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    image_filename = db.Column(db.String(255))
    ai_prediction = db.Column(db.String(100))
    ai_confidence = db.Column(db.Float)
    severity = db.Column(db.String(20), default="Medium")
    priority = db.Column(db.String(20), default="Medium")
    status = db.Column(db.String(30), default="Submitted")

    # Link duplicate complaint to its original complaint
    duplicate_of_id = db.Column(
        db.Integer,
        db.ForeignKey("complaint.id"),
        nullable=True
    )

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    assignments = db.relationship("Assignment", backref="complaint", lazy=True)
    maintenance = db.relationship("Maintenance", backref="complaint", lazy=True)


class Assignment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=False)
    worker_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    assigned_at = db.Column(db.DateTime, default=datetime.utcnow)
    deadline = db.Column(db.Date)
    worker = db.relationship("User")

class Maintenance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=False)
    worker_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    before_image = db.Column(db.String(255))
    after_image = db.Column(db.String(255))
    remarks = db.Column(db.Text)
    completed_at = db.Column(db.DateTime, default=datetime.utcnow)
    verification_status = db.Column(db.String(20), default="Pending")
    worker = db.relationship("User")

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    rating = db.Column(db.Integer, nullable=False)
    comments = db.Column(db.Text)

class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    message = db.Column(db.String(255), nullable=False)
    is_read = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ComplaintSupport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey("complaint.id"), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    __table_args__ = (db.UniqueConstraint("complaint_id", "user_id"),)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

def role_required(*roles):
    def decorator(fn):
        @wraps(fn)
        @login_required
        def wrapped(*args, **kwargs):
            if current_user.role not in roles:
                abort(403)
            return fn(*args, **kwargs)
        return wrapped
    return decorator

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def save_upload(file):
    if file and file.filename and allowed_file(file.filename):
        safe = secure_filename(file.filename)
        unique = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}_{safe}"
        file.save(os.path.join(app.config["UPLOAD_FOLDER"], unique))
        return unique
    return None

def distance_m(lat1, lon1, lat2, lon2):
    from math import radians, sin, cos, asin, sqrt
    if None in (lat1, lon1, lat2, lon2): return 999999
    dlat, dlon = radians(lat2-lat1), radians(lon2-lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 6371000 * 2 * asin(sqrt(a))

def health_score(asset):
    # Transparent planning indicator only; not an engineering safety assessment.
    score = 100
    score -= {"Good": 0, "Moderate": 12, "Poor": 28, "Critical": 45}.get(asset.condition, 12)
    related = Complaint.query.filter_by(asset_id=asset.id).all()
    score -= min(25, len(related) * 5)
    repairs = Maintenance.query.join(Complaint).filter(Complaint.asset_id == asset.id).count()
    score -= min(15, repairs * 3)
    if asset.installation_date:
        age = (date.today() - asset.installation_date).days / 365.25
        score -= min(10, int(age / 2))
    if not asset.last_inspection_date:
        score -= 10
    else:
        days = (date.today() - asset.last_inspection_date).days
        if days > 365: score -= 10
        elif days > 180: score -= 5
    return max(0, min(100, score))
def maintenance_advice(asset):
    score = health_score(asset)

    days_since_inspection = None

    if asset.last_inspection_date:
        days_since_inspection = (
            date.today() - asset.last_inspection_date
        ).days

    if asset.condition == "Critical" or score < 40:
        return {
            "priority": "Critical",
            "status": "Immediate Maintenance",
            "recommendation": "Urgent inspection and repair required."
        }

    elif asset.condition == "Poor" or score < 60:
        return {
            "priority": "High",
            "status": "Maintenance Required",
            "recommendation": "Schedule maintenance and inspect damage."
        }

    elif days_since_inspection is None or days_since_inspection > 365:
        return {
            "priority": "Medium",
            "status": "Inspection Overdue",
            "recommendation": "Schedule an infrastructure inspection."
        }

    elif days_since_inspection > 180:
        return {
            "priority": "Medium",
            "status": "Inspection Due Soon",
            "recommendation": "Plan the next preventive inspection."
        }

    return {
        "priority": "Low",
        "status": "Healthy",
        "recommendation": "Continue routine monitoring."
    }

def notify(user_id, message):
    db.session.add(Notification(user_id=user_id, message=message))

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name, email = request.form["name"].strip(), request.form["email"].strip().lower()
        password = request.form["password"]
        role = request.form.get("role", "citizen")
        if role not in ("citizen", "worker"): role = "citizen"
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
        elif len(password) < 6:
            flash("Password must contain at least 6 characters.", "warning")
        else:
            user = User(name=name, email=email, password_hash=generate_password_hash(password), role=role)
            db.session.add(user); db.session.commit()
            flash("Account created. You can now log in.", "success")
            return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(email=request.form["email"].strip().lower()).first()
        if user and check_password_hash(user.password_hash, request.form["password"]):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("home"))

@app.route("/dashboard")
@login_required
def dashboard():

    if current_user.role == "admin":

        complaints = Complaint.query.order_by(
            Complaint.created_at.desc()
        ).all()

        # Automatic overdue assignment checking
        today = date.today()

        overdue_assignments = Assignment.query.filter(
            Assignment.deadline < today
        ).all()

        for assignment in overdue_assignments:
            complaint = assignment.complaint

            if complaint.status not in (
                "Completed", "Rejected", "Duplicate"
            ):
                message = (
                    f"OVERDUE: complaint #{complaint.id} "
                    f"has passed its deadline."
                )

                existing_alert = Notification.query.filter_by(
                    user_id=assignment.worker_id,
                    message=message
                ).first()

                if not existing_alert:
                    notify(assignment.worker_id, message)

        db.session.commit()

        assets = Asset.query.all()

        maintenance_alerts = [
            {
                "asset": asset,
                **maintenance_advice(asset)
            }
            for asset in assets
            if maintenance_advice(asset)["priority"] != "Low"
        ]

        workers = User.query.filter_by(role="worker").all()

        return render_template(
            "admin.html",
            complaints=complaints,
            assets=assets,
            workers=workers,
            health_score=health_score,
            maintenance_alerts=maintenance_alerts
        )

    if current_user.role == "worker":
        assignments = Assignment.query.filter_by(
            worker_id=current_user.id
        ).order_by(Assignment.assigned_at.desc()).all()

        return render_template(
            "worker.html",
            assignments=assignments
        )

    complaints = Complaint.query.filter_by(
        user_id=current_user.id
    ).order_by(Complaint.created_at.desc()).all()

    return render_template(
        "citizen.html",
        complaints=complaints
    )

@app.route("/complaint/new", methods=["GET", "POST"])
@role_required("citizen")
def new_complaint():
    if request.method == "POST":
        image = request.files.get("image")
        if image and image.filename and not allowed_file(image.filename):
            flash("Only PNG, JPG, JPEG and WEBP images are allowed.", "danger")
            return redirect(url_for("new_complaint"))
        lat = request.form.get("latitude") or None
        lon = request.form.get("longitude") or None
        lat = float(lat) if lat else None
        lon = float(lon) if lon else None
        category = request.form["category"]
        nearby = []
        if lat is not None and lon is not None:
            for c in Complaint.query.filter_by(category=category).filter(Complaint.status.notin_(["Completed", "Rejected"])).all():
                if distance_m(lat, lon, c.latitude, c.longitude) <= 50:
                    nearby.append(c)
        if nearby:
            flash(f"Possible duplicate found: complaint #{nearby[0].id}. You can support it instead of creating another report.", "warning")
            return redirect(url_for("dashboard"))
               # Save uploaded image
        image_filename = save_upload(image)

        # Default AI values
        ai_prediction = None
        ai_confidence = None

        # Run both AI models for road/pothole images
        if image_filename and category == "Road/Pothole":
            image_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                image_filename
            )

            try:
                comparison = compare_damage(image_path)

                baseline = comparison["baseline"]
                customised = comparison["customised"]

                baseline_best = max(
                    baseline,
                    key=lambda x: x["confidence"],
                    default=None
                )

                customised_best = max(
                    customised,
                    key=lambda x: x["confidence"],
                    default=None
                )

                results_text = []

                if baseline_best:
                    results_text.append(
                        f"B:{baseline_best['damage']} "
                        f"{baseline_best['confidence']}%"
                    )

                if customised_best:
                    results_text.append(
                        f"C:{customised_best['damage']} "
                        f"{customised_best['confidence']}%"
                    )

                if results_text:
                    ai_prediction = "; ".join(results_text)

                    all_results = [
                        result for result in [baseline_best, customised_best]
                        if result
                    ]

                    ai_confidence = max(
                        result["confidence"] for result in all_results
                    )

                else:
                    ai_prediction = "No pothole detected"

            except Exception as error:
                print("AI detection error:", error)
                flash(
                    "Complaint saved, but AI detection could not be completed.",
                    "warning"
                )

        # Create complaint
        complaint = Complaint(
            user_id=current_user.id,
            category=category,
            description=request.form["description"],
            location=request.form["location"],
            latitude=lat,
            longitude=lon,
            image_filename=image_filename,
            ai_prediction=ai_prediction,
            ai_confidence=ai_confidence,
            severity=request.form.get("severity", "Medium"),
            priority=request.form.get("severity", "Medium")
        )
        db.session.add(complaint)
        db.session.commit()

        flash(f"Complaint #{complaint.id} submitted successfully.", "success")
        return redirect(url_for("dashboard"))
    return render_template("new_complaint.html")

@app.route("/complaint/<int:complaint_id>/support", methods=["POST"])
@role_required("citizen")
def support_complaint(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)
    existing = ComplaintSupport.query.filter_by(complaint_id=complaint.id, user_id=current_user.id).first()
    if not existing and complaint.user_id != current_user.id:
        db.session.add(ComplaintSupport(complaint_id=complaint.id, user_id=current_user.id))
        db.session.commit()
        flash("You supported this complaint.", "success")
    return redirect(url_for("dashboard"))

@app.route("/complaint/<int:complaint_id>/status", methods=["POST"])
@role_required("admin")
def update_status(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)
    status = request.form.get("status")
    if status in STATUSES:
        complaint.status = status
        notify(complaint.user_id, f"Complaint #{complaint.id} status changed to {status}.")
        db.session.commit()
        flash("Complaint status updated.", "success")
    return redirect(url_for("dashboard"))

@app.route("/complaint/<int:complaint_id>/mark-duplicate", methods=["POST"])
@role_required("admin")
def mark_duplicate(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)

    original_id = request.form.get("original_id", type=int)

    if not original_id or original_id == complaint.id:
        flash("Please select a valid original complaint.", "danger")
        return redirect(url_for("dashboard"))

    original = Complaint.query.get(original_id)

    if not original:
        flash("Original complaint not found.", "danger")
        return redirect(url_for("dashboard"))

    if original.category != complaint.category:
        flash("Both complaints must have the same category.", "danger")
        return redirect(url_for("dashboard"))

    if original.status == "Duplicate" or original.duplicate_of_id:
        flash("Select an original complaint, not another duplicate.", "danger")
        return redirect(url_for("dashboard"))

    complaint.duplicate_of_id = original.id
    complaint.status = "Duplicate"

    notify(
        complaint.user_id,
        f"Your complaint #{complaint.id} was marked as a duplicate of complaint #{original.id}."
    )

    db.session.commit()

    flash(
        f"Complaint #{complaint.id} marked as a duplicate of #{original.id}.",
        "success"
    )

    return redirect(url_for("dashboard"))
@app.route("/complaint/<int:complaint_id>/assign", methods=["POST"])
@role_required("admin")
def assign_worker(complaint_id):
    complaint = Complaint.query.get_or_404(complaint_id)
    worker = User.query.filter_by(id=request.form.get("worker_id"), role="worker").first()
    if worker:
        deadline_str = request.form.get("deadline")
        deadline = datetime.strptime(deadline_str, "%Y-%m-%d").date() if deadline_str else date.today() + timedelta(days=3)
        db.session.add(Assignment(complaint_id=complaint.id, worker_id=worker.id, deadline=deadline))
        complaint.status = "Assigned"
        notify(worker.id, f"You have been assigned complaint #{complaint.id}.")
        notify(complaint.user_id, f"Complaint #{complaint.id} has been assigned.")
        db.session.commit()
        flash("Worker assigned.", "success")
    return redirect(url_for("dashboard"))

@app.route("/worker/repair/<int:complaint_id>", methods=["POST"])
@role_required("worker")
def submit_repair(complaint_id):
    assignment = Assignment.query.filter_by(complaint_id=complaint_id, worker_id=current_user.id).first_or_404()
    before = save_upload(request.files.get("before_image"))
    after = save_upload(request.files.get("after_image"))
    if not after:
        flash("Please upload a valid after-repair image.", "danger")
        return redirect(url_for("dashboard"))
    maintenance = Maintenance(complaint_id=complaint_id, worker_id=current_user.id,
        before_image=before, after_image=after, remarks=request.form.get("remarks", ""))
    db.session.add(maintenance)
    assignment.complaint.status = "Under Verification"
    notify(assignment.complaint.user_id, f"Repair submitted for verification for complaint #{complaint_id}.")
    db.session.commit()
    flash("Repair submitted for admin verification.", "success")
    return redirect(url_for("dashboard"))

@app.route("/maintenance/<int:maintenance_id>/verify", methods=["POST"])
@role_required("admin")
def verify_repair(maintenance_id):
    item = Maintenance.query.get_or_404(maintenance_id)
    decision = request.form.get("decision")
    if decision == "approve":
        item.verification_status = "Approved"
        item.complaint.status = "Completed"
    else:
        item.verification_status = "Rejected"
        item.complaint.status = "In Progress"
    notify(item.complaint.user_id, f"Repair verification for complaint #{item.complaint_id}: {item.verification_status}.")
    db.session.commit()
    flash("Repair verification saved.", "success")
    return redirect(url_for("dashboard"))

@app.route("/asset/new", methods=["GET", "POST"])
@role_required("admin")
def new_asset():
    if request.method == "POST":
        category = request.form["category"]

        prefixes = {
            "Road": "PIAMS-ROAD-",
            "Streetlight": "PIAMS-LIGHT-",
            "Drainage": "PIAMS-DRAIN-",
            "Water Pipeline": "PIAMS-WATER-"
        }

        prefix = prefixes[category]

        existing_assets = Asset.query.filter(
            Asset.asset_code.like(f"{prefix}%")
        ).all()

        used_numbers = []

        for existing in existing_assets:
            suffix = existing.asset_code[len(prefix):]
            if suffix.isdigit():
                used_numbers.append(int(suffix))

        next_number = max(used_numbers, default=0) + 1
        asset_code = f"{prefix}{next_number:03d}"

        asset = Asset(
            asset_code=asset_code,
            name=request.form["name"].strip(),
            category=category,
            location=request.form["location"].strip(),
            landmark=request.form.get("landmark", "").strip(),
            latitude=None,
            longitude=None,
            condition=request.form.get("condition", "Good"),
            installation_date=datetime.strptime(
                request.form["installation_date"], "%Y-%m-%d"
            ).date() if request.form.get("installation_date") else None,
            last_inspection_date=datetime.strptime(
                request.form["last_inspection_date"], "%Y-%m-%d"
            ).date() if request.form.get("last_inspection_date") else None
        )

        db.session.add(asset)
        db.session.commit()

        try:
            import qrcode
            qr = qrcode.make(
                url_for("asset_detail", asset_id=asset.id, _external=True)
            )
            filename = f"asset_{asset.id}.png"
            qr.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))
            asset.qr_filename = filename
            db.session.commit()
        except Exception:
            pass

        flash(f"Asset {asset.asset_code} registered successfully.", "success")
        return redirect(url_for("dashboard"))

    return render_template("new_asset.html")

@app.route("/asset/<int:asset_id>")
def asset_detail(asset_id):
    asset = Asset.query.get_or_404(asset_id)
    complaints = Complaint.query.filter_by(asset_id=asset.id).all()
    return render_template("asset_detail.html", asset=asset, score=health_score(asset), complaints=complaints)

@app.route("/map")
@login_required
def map_view():
    complaints = Complaint.query.filter(Complaint.latitude.isnot(None), Complaint.longitude.isnot(None)).all()
    points = [{"lat": c.latitude, "lon": c.longitude, "title": f"#{c.id} {c.category}", "status": c.status} for c in complaints]
    return render_template("map.html", points=points)

@app.route("/notifications")
@login_required
def notifications():
    items = Notification.query.filter_by(user_id=current_user.id).order_by(Notification.created_at.desc()).all()
    for item in items: item.is_read = True
    db.session.commit()
    return render_template("notifications.html", items=items)

@app.route("/admin/escalate", methods=["POST"])
@role_required("admin")
def escalate_overdue():
    today = date.today()
    count = 0
    for assignment in Assignment.query.filter(Assignment.deadline < today).all():
        if assignment.complaint.status not in ("Completed", "Rejected"):
            notify(assignment.worker_id, f"OVERDUE: complaint #{assignment.complaint_id} has passed its deadline.")
            count += 1
    db.session.commit()
    flash(f"Overdue check complete. {count} overdue assignment alert(s) created.", "info")
    return redirect(url_for("dashboard"))

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.errorhandler(403)
def forbidden(_): return render_template("error.html", message="You do not have permission to access this page."), 403

@app.cli.command("create-admin")
def create_admin():
    """Create a default admin: admin@piams.local / Admin@123 (change after first login)."""
    db.create_all()
    if not User.query.filter_by(email="admin@piams.local").first():
        db.session.add(User(name="PIAMS Admin", email="admin@piams.local",
            password_hash=generate_password_hash("Admin@123"), role="admin"))
        db.session.commit()
        print("Admin created: admin@piams.local / Admin@123")
    else: print("Admin already exists.")

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
