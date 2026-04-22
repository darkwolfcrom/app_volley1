from pathlib import Path
from app.video_utils import extract_frames
from datetime import datetime
import shutil


from datetime import datetime
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from app.pose_utils import (
    detect_pose_on_image,
    extract_pose_landmarks,
    calculate_angle,
    get_right_arm_angle_from_image,
    get_left_arm_angle_from_image,
    get_right_arm_angle_from_image_if_visible,
    get_left_arm_angle_from_image_if_visible,
    get_arm_feedback,
    translate_hand,
    find_max_velocity_frame,
    get_dominant_arm_points,
    compute_contact_candidate_score,
    get_contact_feedback,
    is_attack_like_frame,
    refine_contact_frame_forward,
    get_pre_contact_feedback,
    get_visibility_average_for_dominant_arm,
    is_service_like_frame,
    get_service_feedback,
    get_pre_service_feedback,
    get_contact_height_feedback,
    get_recommended_drills,
    generate_coach_answer,
    generate_adaptive_training_plan,
    detect_skill_type_from_frames,
    compute_wrist_motion_score,
    compute_enhanced_contact_score,
)
from app.db import Base, engine, SessionLocal
from app.models import PlayerProfile, DailyStat, VideoUpload, VideoAnalysisResult

app = FastAPI()
app.mount("/frames", StaticFiles(directory="frames"), name="frames")
templates = Jinja2Templates(directory="app/templates")
app.mount("/annotated_frames", StaticFiles(directory="annotated_frames"), name="annotated_frames")
Base.metadata.create_all(bind=engine)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.post("/get-last-frame-points")
def get_last_frame_points():
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return {"error": "Aucune frame disponible."}

    last_frame = str(frame_files[-1])

    try:
        points = extract_pose_landmarks(last_frame)

        return {
            "message": "Points extraits",
            "frame": last_frame,
            "points": points
        }

    except Exception as e:
        return {
            "error": "Échec extraction",
            "details": str(e)
        }
def compute_summary_and_recommendation(db: Session):
    latest_profile = (
        db.query(PlayerProfile)
        .order_by(PlayerProfile.id.desc())
        .first()
    )

    latest_stat = (
        db.query(DailyStat)
        .order_by(DailyStat.id.desc())
        .first()
    )

    latest_video = (
        db.query(VideoUpload)
        .order_by(VideoUpload.id.desc())
        .first()
    )

    recent_stats = (
        db.query(DailyStat)
        .order_by(DailyStat.id.desc())
        .limit(5)
        .all()
    )

    all_stats = db.query(DailyStat).all()

    if all_stats:
        average_energy = round(
            sum(stat.energy_level for stat in all_stats) / len(all_stats), 1
        )
        total_serves = sum(stat.serves_done for stat in all_stats)
        total_attacks = sum(stat.attacks_done for stat in all_stats)
        average_session_rating = round(
            sum(stat.session_rating for stat in all_stats) / len(all_stats), 1
        )
    else:
        average_energy = None
        total_serves = 0
        total_attacks = 0
        average_session_rating = None

    recommendation = "Ajoute quelques données pour recevoir une recommandation."

    if all_stats:
        if average_energy is not None and average_energy <= 4:
            recommendation = "Ton énergie moyenne est basse : privilégie aujourd’hui une séance légère, courte et très technique."
        elif average_session_rating is not None and average_session_rating <= 5:
            recommendation = "Tes notes de séance sont assez basses : réduis le volume et concentre-toi sur la qualité d’exécution."
        elif total_serves > total_attacks * 1.5:
            recommendation = "Tu travailles beaucoup plus le service que l’attaque : rééquilibre ta prochaine séance avec davantage de frappes."
        elif total_attacks > total_serves * 1.5:
            recommendation = "Tu travailles beaucoup plus l’attaque que le service : ajoute du travail de régularité au service."
        else:
            recommendation = "Ton volume est assez équilibré : continue avec une séance technique régulière et propre."

    return {
        "profile": latest_profile,
        "stat": latest_stat,
        "latest_video": latest_video,
        "recent_stats": recent_stats,
        "average_energy": average_energy,
        "total_serves": total_serves,
        "total_attacks": total_attacks,
        "average_session_rating": average_session_rating,
        "recommendation": recommendation,
    }


def build_daily_plan(average_energy, total_serves, total_attacks):
    if average_energy is None:
        return {
            "title": "Plan par défaut",
            "duration": "30 minutes",
            "blocks": [
                "5 min : mobilité générale",
                "10 min : travail technique service",
                "10 min : travail technique attaque",
                "5 min : retour au calme",
            ],
        }

    if average_energy <= 4:
        return {
            "title": "Séance légère technique",
            "duration": "25 minutes",
            "blocks": [
                "5 min : mobilité + échauffement articulaire",
                "10 min : gestes techniques lents et contrôlés au service",
                "5 min : travail d’approche sans saut maximal",
                "5 min : étirements légers et respiration",
            ],
        }

    if total_serves > total_attacks * 1.5:
        return {
            "title": "Priorité attaque",
            "duration": "45 minutes",
            "blocks": [
                "10 min : échauffement dynamique",
                "10 min : approche d’attaque sans ballon",
                "15 min : frappes contrôlées et recherche de contact haut",
                "5 min : séries de services de précision",
                "5 min : retour au calme",
            ],
        }

    if total_attacks > total_serves * 1.5:
        return {
            "title": "Priorité service",
            "duration": "45 minutes",
            "blocks": [
                "10 min : échauffement dynamique",
                "15 min : routine de lancer de balle",
                "10 min : séries de services placés",
                "5 min : quelques attaques propres à intensité modérée",
                "5 min : retour au calme",
            ],
        }

    return {
        "title": "Séance équilibrée",
        "duration": "40 minutes",
        "blocks": [
            "10 min : échauffement complet",
            "10 min : travail service",
            "10 min : travail attaque",
            "5 min : déplacements techniques",
            "5 min : retour au calme",
        ],
    }


@app.get("/")
def home(request: Request):
    db: Session = SessionLocal()
    context = compute_summary_and_recommendation(db)
    db.close()

    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context=context
    )


@app.get("/daily-plan")
def daily_plan(request: Request):
    db: Session = SessionLocal()
    context = compute_summary_and_recommendation(db)

    plan = build_daily_plan(
        context["average_energy"],
        context["total_serves"],
        context["total_attacks"]
    )

    db.close()

    return templates.TemplateResponse(
        request=request,
        name="daily_plan.html",
        context={
            "profile": context["profile"],
            "recommendation": context["recommendation"],
            "plan": plan,
        }
    )


@app.post("/save-profile")
def save_profile(
    name: str = Form(...),
    age: int = Form(...),
    height: int = Form(...),
    position: str = Form(...),
    dominant_hand: str = Form(...)
):
    db: Session = SessionLocal()

    new_profile = PlayerProfile(
        name=name,
        age=age,
        height=height,
        position=position,
        dominant_hand=dominant_hand
    )

    db.add(new_profile)
    db.commit()
    db.refresh(new_profile)
    db.close()

    return RedirectResponse(url="/", status_code=303)


@app.post("/save-stat")
def save_stat(
    energy_level: int = Form(...),
    serves_done: int = Form(...),
    attacks_done: int = Form(...),
    session_rating: int = Form(...),
    notes: str = Form("")
):
    db: Session = SessionLocal()

    new_stat = DailyStat(
        energy_level=energy_level,
        serves_done=serves_done,
        attacks_done=attacks_done,
        session_rating=session_rating,
        notes=notes
    )

    db.add(new_stat)
    db.commit()
    db.refresh(new_stat)
    db.close()

    return RedirectResponse(url="/", status_code=303)


@app.post("/upload-video")
def upload_video(
    skill_type: str = Form(...),
    notes: str = Form(""),
    video: UploadFile = File(...)
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    original_name = video.filename
    extension = Path(original_name).suffix

    new_filename = f"{timestamp}{extension}"
    file_path = UPLOAD_DIR / new_filename

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    db: Session = SessionLocal()

    new_video = VideoUpload(
        filename=new_filename,
        file_path=str(file_path),
        skill_type=skill_type,
        notes=notes,
        uploaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    db.add(new_video)
    db.commit()
    db.refresh(new_video)
    db.close()

    return RedirectResponse(url="/", status_code=303)
@app.post("/extract-last-video-frames")
def extract_last_video_frames():
    db: Session = SessionLocal()

    latest_video = (
        db.query(VideoUpload)
        .order_by(VideoUpload.id.desc())
        .first()
    )

    db.close()

    if not latest_video:
        return {"error": "Aucune vidéo disponible."}

    video_path = latest_video.file_path
    output_dir = "frames"

    try:
        saved_frames = extract_frames(
            video_path=video_path,
            output_dir=output_dir,
            every_n_frames=1
        )

        return {
            "message": "Frames extraites avec succès",
            "video": latest_video.filename,
            "video_path": video_path,
            "frames_saved": len(saved_frames),
            "files": [f.replace("frames\\", "") for f in saved_frames]
        }

    except Exception as e:
        return {
            "error": "Échec de l'extraction des frames",
            "details": str(e),
            "video": latest_video.filename,
            "video_path": video_path
        }
@app.post("/detect-pose-on-last-frame")
def detect_pose_on_last_frame():
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return {"error": "Aucune frame disponible. Extrais d'abord des frames."}

    last_frame = frame_files[-1]

    try:
        annotated_path = detect_pose_on_image(
            image_path=str(last_frame),
            output_dir="annotated_frames"
        )

        return {
            "message": "Pose détectée avec succès",
            "input_frame": str(last_frame),
            "annotated_frame": annotated_path
        }

    except Exception as e:
        return {
            "error": "Échec de la détection du squelette",
            "details": str(e)
        }
@app.get("/view-annotated-frames")
def view_annotated_frames(request: Request):
    from pathlib import Path

    annotated_dir = Path("annotated_frames")
    files = [f.name for f in annotated_dir.glob("*.jpg")]

    return templates.TemplateResponse(
        request=request,
        name="annotated_frames.html",
        context={"frames": files}
    )
@app.get("/view-frames")
def view_frames(request: Request):
    from pathlib import Path

    frames_dir = Path("frames")
    files = [f.name for f in frames_dir.glob("*.jpg")]

    return templates.TemplateResponse(
        request=request,
        name="frames.html",
        context={"frames": files}
    )
    return {
        "message": "Frames extraites avec succès",
        "video": latest_video.filename,
        "frames_saved": len(saved_frames),
        "files": saved_frames
    }
@app.post("/get-last-frame-right-arm-angle")
def get_last_frame_right_arm_angle():
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return {"error": "Aucune frame disponible."}

    last_frame = str(frame_files[-1])

    try:
        points = extract_pose_landmarks(last_frame)

        right_shoulder = points[12]
        right_elbow = points[14]
        right_wrist = points[16]

        angle = calculate_angle(
            right_shoulder,
            right_elbow,
            right_wrist
        )

        return {
            "message": "Angle du bras droit calculé",
            "frame": last_frame,
            "right_arm_angle_deg": angle,
            "used_points": {
                "right_shoulder": right_shoulder,
                "right_elbow": right_elbow,
                "right_wrist": right_wrist
            }
        }

    except Exception as e:
        return {
            "error": "Échec du calcul de l'angle du bras droit",
            "details": str(e)
        }
@app.post("/analyze-right-arm-angles")
def analyze_right_arm_angles():
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return {"error": "Aucune frame disponible."}

    results = []

    for frame_file in frame_files:
        try:
            angle = get_right_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            results.append({
                "frame": frame_file.name,
                "angle": angle
            })
        except Exception:
            # On ignore les frames où le corps n'est pas détecté correctement
            continue

    if not results:
        return {"error": "Aucun angle n'a pu être calculé."}

    angle_values = [item["angle"] for item in results]

    min_angle = min(angle_values)
    max_angle = max(angle_values)
    avg_angle = round(sum(angle_values) / len(angle_values), 2)

    return {
        "message": "Analyse des angles du bras droit terminée",
        "angles_count": len(results),
        "angles": results,
        "min_angle": min_angle,
        "max_angle": max_angle,
        "avg_angle": avg_angle
    }
@app.get("/view-right-arm-analysis")
def view_right_arm_analysis(request: Request):
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="right_arm_analysis.html",
            context={
                "error": "Aucune frame disponible.",
                "results": [],
                "angles_count": 0,
                "min_angle": None,
                "max_angle": None,
                "avg_angle": None,
            }
        )

    results = []

    for frame_file in frame_files:
        try:
            angle = get_right_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            results.append({
                "frame": frame_file.name,
                "angle": angle
            })
        except Exception:
            continue

    if not results:
        return templates.TemplateResponse(
            request=request,
            name="right_arm_analysis.html",
            context={
                "error": "Aucun angle n'a pu être calculé.",
                "results": [],
                "angles_count": 0,
                "min_angle": None,
                "max_angle": None,
                "avg_angle": None,
            }
        )

    angle_values = [item["angle"] for item in results]

    return templates.TemplateResponse(
        request=request,
        name="right_arm_analysis.html",
        context={
            "error": None,
            "results": results,
            "angles_count": len(results),
            "min_angle": min(angle_values),
            "max_angle": max(angle_values),
            "avg_angle": round(sum(angle_values) / len(angle_values), 2),
        }
    )
@app.post("/analyze-left-arm-angles")
def analyze_left_arm_angles():
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return {"error": "Aucune frame disponible."}

    results = []

    for frame_file in frame_files:
        try:
            angle = get_left_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            results.append({
                "frame": frame_file.name,
                "angle": angle
            })
        except Exception:
            continue

    if not results:
        return {"error": "Aucun angle n'a pu être calculé."}

    angle_values = [item["angle"] for item in results]

    return {
        "message": "Analyse des angles du bras gauche terminée",
        "angles_count": len(results),
        "angles": results,
        "min_angle": min(angle_values),
        "max_angle": max(angle_values),
        "avg_angle": round(sum(angle_values) / len(angle_values), 2)
    }
@app.get("/view-left-arm-analysis")
def view_left_arm_analysis(request: Request):
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="left_arm_analysis.html",
            context={
                "error": "Aucune frame disponible.",
                "results": [],
                "angles_count": 0,
                "min_angle": None,
                "max_angle": None,
                "avg_angle": None,
            }
        )

    results = []

    for frame_file in frame_files:
        try:
            angle = get_left_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            results.append({
                "frame": frame_file.name,
                "angle": angle
            })
        except Exception:
            continue

    if not results:
        return templates.TemplateResponse(
            request=request,
            name="left_arm_analysis.html",
            context={
                "error": "Aucun angle n'a pu être calculé.",
                "results": [],
                "angles_count": 0,
                "min_angle": None,
                "max_angle": None,
                "avg_angle": None,
            }
        )

    angle_values = [item["angle"] for item in results]

    return templates.TemplateResponse(
        request=request,
        name="left_arm_analysis.html",
        context={
            "error": None,
            "results": results,
            "angles_count": len(results),
            "min_angle": min(angle_values),
            "max_angle": max(angle_values),
            "avg_angle": round(sum(angle_values) / len(angle_values), 2),
        }
    )
@app.get("/view-arms-comparison")
def view_arms_comparison(request: Request):
    from pathlib import Path

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="arms_comparison.html",
            context={
                "error": "Aucune frame disponible.",
                "results": [],
                "right_avg": None,
                "left_avg": None,
                "avg_diff": None,
            }
        )

    results = []

    for frame_file in frame_files:
        try:
            right_angle = get_right_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            left_angle = get_left_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)

            diff = round(abs(right_angle - left_angle), 2)

            results.append({
                "frame": frame_file.name,
                "right_angle": right_angle,
                "left_angle": left_angle,
                "diff": diff
            })
        except Exception:
            continue

    if not results:
        return templates.TemplateResponse(
            request=request,
            name="arms_comparison.html",
            context={
                "error": "Aucune frame exploitable pour comparer les deux bras.",
                "results": [],
                "right_avg": None,
                "left_avg": None,
                "avg_diff": None,
            }
        )

    right_values = [item["right_angle"] for item in results]
    left_values = [item["left_angle"] for item in results]
    diff_values = [item["diff"] for item in results]

    return templates.TemplateResponse(
        request=request,
        name="arms_comparison.html",
        context={
            "error": None,
            "results": results,
            "right_avg": round(sum(right_values) / len(right_values), 2),
            "left_avg": round(sum(left_values) / len(left_values), 2),
            "avg_diff": round(sum(diff_values) / len(diff_values), 2),
        }
    )
@app.get("/view-arms-chart")
def view_arms_chart(request: Request):
    from pathlib import Path
    import json

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="arms_chart.html",
            context={
                "error": "Aucune frame disponible.",
                "chart_data_json": "[]"
            }
        )

    chart_data = []

    for index, frame_file in enumerate(frame_files):
        try:
            right_angle = get_right_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)
            left_angle = get_left_arm_angle_from_image_if_visible(str(frame_file), threshold=0.7)

            chart_data.append({
                "frame_index": index,
                "frame_name": frame_file.name,
                "right_angle": right_angle,
                "left_angle": left_angle
            })
        except Exception:
            continue

    if not chart_data:
        return templates.TemplateResponse(
            request=request,
            name="arms_chart.html",
            context={
                "error": "Aucune frame exploitable pour tracer les angles.",
                "chart_data_json": "[]"
            }
        )

    return templates.TemplateResponse(
        request=request,
        name="arms_chart.html",
        context={
            "error": None,
            "chart_data_json": json.dumps(chart_data)
        }
    )
@app.get("/view-max-dominant-arm-frame")
def view_max_dominant_arm_frame(request: Request):
    from pathlib import Path

    db: Session = SessionLocal()
    latest_profile = (
        db.query(PlayerProfile)
        .order_by(PlayerProfile.id.desc())
        .first()
    )
    db.close()

    if not latest_profile:
        return templates.TemplateResponse(
            request=request,
            name="max_dominant_arm_frame.html",
            context={"error": "Aucun profil trouvé."}
        )

    dominant_hand = latest_profile.dominant_hand
    dominant_hand_label = translate_hand(dominant_hand)

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="max_dominant_arm_frame.html",
            context={"error": "Aucune frame disponible."}
        )

    best_frame = None
    best_angle = None

    for frame_file in frame_files:
        try:
            if dominant_hand == "right":
                angle = get_right_arm_angle_from_image_if_visible(
                    str(frame_file),
                    threshold=0.7
                )
            else:
                angle = get_left_arm_angle_from_image_if_visible(
                    str(frame_file),
                    threshold=0.7
                )

            if best_angle is None or angle > best_angle:
                best_angle = angle
                best_frame = frame_file.name

        except Exception:
            continue
    feedback = get_arm_feedback(best_angle)

    if best_frame is None:
        return templates.TemplateResponse(
            request=request,
            name="max_dominant_arm_frame.html",
            context={"error": "Aucune frame exploitable."}
        )

    annotated_path = detect_pose_on_image(
        image_path=str(Path("frames") / best_frame),
        output_dir="annotated_frames"
    )

    annotated_filename = Path(annotated_path).name

    return templates.TemplateResponse(
         request=request,
         name="max_dominant_arm_frame.html",
         context={
             "error": None,
             "best_frame": best_frame,
              "best_angle": best_angle,
             "dominant_hand": dominant_hand_label,
             "annotated_frame": annotated_filename,
                "feedback": feedback
             }
)
@app.get("/view-hit-frame")
def view_hit_frame(request: Request):
    from pathlib import Path

    db: Session = SessionLocal()
    profile = db.query(PlayerProfile).order_by(PlayerProfile.id.desc()).first()
    db.close()

    if not profile:
        return templates.TemplateResponse(
            request=request,
            name="hit_frame.html",
            context={"error": "Aucun profil trouvé."}
        )

    dominant_hand = profile.dominant_hand

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    angles = []
    valid_frames = []

    for frame_file in frame_files:
        try:
            if dominant_hand == "right":
                angle = get_right_arm_angle_from_image_if_visible(str(frame_file), 0.7)
            else:
                angle = get_left_arm_angle_from_image_if_visible(str(frame_file), 0.7)

            angles.append(angle)
            valid_frames.append(frame_file.name)

        except Exception:
            continue

    if len(angles) < 2:
        return templates.TemplateResponse(
            request=request,
            name="hit_frame.html",
            context={"error": "Pas assez de données."}
        )

    best_index = find_max_velocity_frame(angles)

    best_frame = valid_frames[best_index]
    best_angle = angles[best_index]

    annotated_path = detect_pose_on_image(
        image_path=str(Path("frames") / best_frame),
        output_dir="annotated_frames"
    )

    annotated_filename = Path(annotated_path).name

    return templates.TemplateResponse(
        request=request,
        name="hit_frame.html",
        context={
            "error": None,
            "frame": best_frame,
            "angle": best_angle,
            "annotated_frame": annotated_filename
        }
    )
@app.get("/view-contact-candidate")
def view_contact_candidate(request: Request):
    from pathlib import Path

    db: Session = SessionLocal()
    profile = db.query(PlayerProfile).order_by(PlayerProfile.id.desc()).first()
    latest_video = db.query(VideoUpload).order_by(VideoUpload.id.desc()).first()
    db.close()
    if not profile:
        return templates.TemplateResponse(
            request=request,
            name="contact_candidate.html",
            context={"error": "Aucun profil trouvé."}
        )
    if not latest_video:
        return templates.TemplateResponse(
            request=request,
            name="contact_candidate.html",
            context={"error": "Aucune vidéo trouvée."}
        )
    dominant_hand = profile.dominant_hand
    dominant_hand_label = translate_hand(dominant_hand)
    
    

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))
    auto_skill_type = detect_skill_type_from_frames(frame_files, dominant_hand)
    skill_type = auto_skill_type
    
    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="contact_candidate.html",
            context={"error": "Aucune frame disponible."}
        )

    candidates = []
    previous_angle = None
    previous_wrist = None

    for frame_file in frame_files:
        try:
            points = extract_pose_landmarks(str(frame_file))
            if skill_type == "attaque":
                gesture_check = is_attack_like_frame(
         points=points,
         dominant_hand=dominant_hand,
         min_angle=140.0,
          visibility_threshold=0.7
         )

            if not gesture_check["is_attack_like"]:
             continue
    
            elif skill_type == "service":
             gesture_check = is_service_like_frame(
             points=points,
             dominant_hand=dominant_hand,
              min_angle=150.0,
             visibility_threshold=0.7
            )

            if not gesture_check["is_service_like"]:
             continue
            arm_points = get_dominant_arm_points(points, dominant_hand)

            shoulder = arm_points["shoulder"]
            elbow = arm_points["elbow"]
            wrist = arm_points["wrist"]
            wrist_motion_score = compute_wrist_motion_score(previous_wrist, wrist)

            if (
                shoulder["visibility"] < 0.7
                or elbow["visibility"] < 0.7
                or wrist["visibility"] < 0.7
            ):
                continue

            current_angle = calculate_angle(shoulder, elbow, wrist)

            score_details = compute_enhanced_contact_score(
             angle=current_angle,
             wrist_y=wrist["y"],
             wrist_motion_score=wrist_motion_score,
             shoulder_visibility=shoulder["visibility"],
             elbow_visibility=elbow["visibility"],
             wrist_visibility=wrist["visibility"],
            )

            candidates.append({
                "frame": frame_file.name,
                "angle": current_angle,
                "wrist_y": round(wrist["y"], 3),
                "shoulder_y": round(shoulder["y"], 3),
                "score_details": score_details,
                "final_score": score_details["final_score"],
                "wrist_motion_score": wrist_motion_score,
            })

            previous_angle = current_angle
            previous_wrist = wrist

        except Exception:
            continue

    if not candidates:
        return templates.TemplateResponse(
            request=request,
            name="contact_candidate.html",
            context={"error": "Aucune frame exploitable."}
        )
    best_candidate_raw = max(candidates, key=lambda item: item["final_score"])

    frame_name_to_index = {
    frame_file.name: index for index, frame_file in enumerate(frame_files)
    }

    best_start_index = frame_name_to_index[best_candidate_raw["frame"]]

    refined_candidate = refine_contact_frame_forward(
        frame_files=frame_files,
     start_index=best_start_index,
     dominant_hand=dominant_hand,
     max_offset=2,
        visibility_threshold=0.7,
        min_angle=135.0,
    )
    top_candidates = sorted(
    candidates,
    key=lambda item: item["final_score"],
    reverse=True
    )[:3]

    annotated_frames = []

    for candidate in top_candidates:
        annotated_path = detect_pose_on_image(
        image_path=str(Path("frames") / candidate["frame"]),
        output_dir="annotated_frames"
    )
    annotated_filename = Path(annotated_path).name

    annotated_frames.append({
        "frame": candidate["frame"],
        "annotated": annotated_filename,
        "angle": candidate["angle"],
        "score": candidate["final_score"]
    })
    best = refined_candidate if refined_candidate is not None else top_candidates[0]

    velocity_score = 0.0
    for item in candidates:
     if item["frame"] == best["frame_name"] if "frame_name" in best else item["frame"] == best["frame"]:
        velocity_score = item["score_details"]["velocity_score"]
        break

    best_frame_name = best["frame_name"] if "frame_name" in best else best["frame"]

    if skill_type == "service":
     feedbacks = get_service_feedback(
        angle=best["angle"],
        wrist_y=best["wrist_y"]
     )
    else:
     feedbacks = get_contact_feedback(
        angle=best["angle"],
        wrist_y=best["wrist_y"],
        velocity_score=velocity_score
     )
    refined_frame_name = best["frame_name"] if "frame_name" in best else best["frame"]
    best_points = extract_pose_landmarks(str(Path("frames") / best_frame_name))
    height_feedback = get_contact_height_feedback(best_points, dominant_hand)

    refined_annotated_path = detect_pose_on_image(
    image_path=str(Path("frames") / refined_frame_name),
    output_dir="annotated_frames"
)
    refined_annotated_filename = Path(refined_annotated_path).name
    refined_index = best["frame_index"] if "frame_index" in best else frame_name_to_index[best_frame_name]

    pre_contact_results = []
    start_pre_index = max(0, refined_index - 3)

    for i in range(start_pre_index, refined_index):
     frame_file = frame_files[i]

     try:
        points = extract_pose_landmarks(str(frame_file))
        arm_points = get_dominant_arm_points(points, dominant_hand)

        shoulder = arm_points["shoulder"]
        elbow = arm_points["elbow"]
        wrist = arm_points["wrist"]

        if (
            shoulder["visibility"] < 0.7
            or elbow["visibility"] < 0.7
            or wrist["visibility"] < 0.7
        ):
            continue

        angle = calculate_angle(shoulder, elbow, wrist)

        pre_contact_results.append({
            "frame": frame_file.name,
            "angle": round(angle, 2)
        })

     except Exception:
        continue

    pre_contact_angles = [item["angle"] for item in pre_contact_results]

    if skill_type == "service":
        pre_contact_feedbacks = get_pre_service_feedback(pre_contact_angles)
    else:
     pre_contact_feedbacks = get_pre_contact_feedback(pre_contact_angles)
    latest_video = (
    db.query(VideoUpload)
    .order_by(VideoUpload.id.desc())
    .first()
    )
    recommended_drills = get_recommended_drills(
    skill_type=skill_type,
    angle=best["angle"],
    height_level=height_feedback["level"],
    pre_feedbacks=pre_contact_feedbacks,
 )

    verdict = "Analyse partielle"
    if feedbacks:
        verdict = " | ".join(feedbacks)

    new_result = VideoAnalysisResult(
        video_filename=latest_video.filename if latest_video else "inconnu",
     dominant_hand=dominant_hand,
     selected_frame=best_frame_name,
     arm_angle=str(best["angle"]),
     wrist_y=str(best["wrist_y"]),
     final_score=str(best["local_score"] if "local_score" in best else best.get("score", "")),
     verdict=verdict,
     created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    db = SessionLocal()
    db.add(new_result)
    db.commit()
    db.close()
    return templates.TemplateResponse(
    request=request,
    name="contact_candidate.html",
    context={
        "error": None,
        "dominant_hand": dominant_hand_label,
        "candidates": annotated_frames,
        "total": len(candidates),
        "feedbacks": feedbacks,
        "refined_candidate": best,
        "refined_annotated_frame": refined_annotated_filename,
        "feedbacks": feedbacks,
        "pre_contact_results": pre_contact_results,
        "pre_contact_feedbacks": pre_contact_feedbacks,
        "skill_type": skill_type,
        "height_feedback": height_feedback,
        "recommended_drills": recommended_drills,
    }
)
@app.get("/video-diagnostic")
def video_diagnostic(request: Request):
    from pathlib import Path

    db: Session = SessionLocal()
    profile = db.query(PlayerProfile).order_by(PlayerProfile.id.desc()).first()
    db.close()
 
    if not profile:
        return templates.TemplateResponse(
            request=request,
            name="video_diagnostic.html",
            context={"error": "Aucun profil trouvé."}
        )

    dominant_hand = profile.dominant_hand
    dominant_hand_label = translate_hand(dominant_hand)

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="video_diagnostic.html",
            context={"error": "Aucune frame disponible."}
        )

    total_frames = len(frame_files)
    detected_pose_count = 0
    good_visibility_count = 0
    attack_like_count = 0
    visibility_values = []

    for frame_file in frame_files:
        try:
            points = extract_pose_landmarks(str(frame_file))
            detected_pose_count += 1

            avg_visibility = get_visibility_average_for_dominant_arm(points, dominant_hand)
            visibility_values.append(avg_visibility)

            if avg_visibility >= 0.7:
                good_visibility_count += 1

            attack_check = is_attack_like_frame(
                points=points,
                dominant_hand=dominant_hand,
                min_angle=140.0,
                visibility_threshold=0.7
            )

            if attack_check["is_attack_like"]:
                attack_like_count += 1

        except Exception:
            continue

    if visibility_values:
        avg_visibility_global = round(sum(visibility_values) / len(visibility_values), 3)
    else:
        avg_visibility_global = 0.0

    pose_detection_rate = round(detected_pose_count / total_frames, 3) if total_frames > 0 else 0.0
    good_visibility_rate = round(good_visibility_count / total_frames, 3) if total_frames > 0 else 0.0
    attack_like_rate = round(attack_like_count / total_frames, 3) if total_frames > 0 else 0.0

    feedbacks = []

    if pose_detection_rate >= 0.7:
        feedbacks.append("Le corps est détecté sur une bonne partie de la vidéo ✅")
    elif pose_detection_rate >= 0.4:
        feedbacks.append("Le corps est détecté de manière partielle : la vidéo est moyenne pour l’analyse ⚠️")
    else:
        feedbacks.append("Le corps est trop peu détecté : vidéo peu exploitable ❌")

    if good_visibility_rate >= 0.5:
        feedbacks.append("Le bras dominant est globalement bien visible ✅")
    elif good_visibility_rate >= 0.2:
        feedbacks.append("Le bras dominant est visible seulement sur une partie limitée de la vidéo ⚠️")
    else:
        feedbacks.append("Le bras dominant est trop peu visible pour une analyse fiable ❌")

    if attack_like_rate >= 0.1:
        feedbacks.append("La vidéo contient des frames compatibles avec une phase d’attaque ✅")
    else:
        feedbacks.append("Très peu de frames ressemblent à une vraie phase d’attaque ⚠️")

    if (
        pose_detection_rate >= 0.7
        and good_visibility_rate >= 0.5
        and attack_like_rate >= 0.1
    ):
        verdict = "Vidéo exploitable pour une analyse technique."
    elif (
        pose_detection_rate >= 0.4
        and good_visibility_rate >= 0.2
    ):
        verdict = "Vidéo partiellement exploitable, mais analyse à interpréter avec prudence."
    else:
        verdict = "Vidéo peu exploitable pour une analyse technique sérieuse."
    
    return templates.TemplateResponse(
        request=request,
        name="video_diagnostic.html",
        context={
            "error": None,
            "dominant_hand": dominant_hand_label,
            "total_frames": total_frames,
            "detected_pose_count": detected_pose_count,
            "good_visibility_count": good_visibility_count,
            "attack_like_count": attack_like_count,
            "avg_visibility_global": avg_visibility_global,
            "pose_detection_rate": pose_detection_rate,
            "good_visibility_rate": good_visibility_rate,
            "attack_like_rate": attack_like_rate,
            "feedbacks": feedbacks,
            "verdict": verdict,
        }
    )
@app.get("/analysis-history")
def analysis_history(request: Request):
    db: Session = SessionLocal()

    results = (
        db.query(VideoAnalysisResult)
        .order_by(VideoAnalysisResult.id.desc())
        .all()
    )

    db.close()
    
    return templates.TemplateResponse(
        request=request,
        name="analysis_history.html",
        context={"results": results}
    )
@app.get("/analysis-summary")
def analysis_summary(request: Request):
    from pathlib import Path

    db: Session = SessionLocal()
    profile = db.query(PlayerProfile).order_by(PlayerProfile.id.desc()).first()
    latest_video = db.query(VideoUpload).order_by(VideoUpload.id.desc()).first()
    db.close()

    if not profile or not latest_video:
        return templates.TemplateResponse(
            request=request,
            name="analysis_summary.html",
            context={"error": "Profil ou vidéo manquant."}
        )

    dominant_hand = profile.dominant_hand
    dominant_hand_label = translate_hand(dominant_hand)
    skill_type = latest_video.skill_type

    frames_dir = Path("frames")
    frame_files = sorted(frames_dir.glob("*.jpg"))

    if not frame_files:
        return templates.TemplateResponse(
            request=request,
            name="analysis_summary.html",
            context={"error": "Aucune frame disponible."}
        )

    candidates = []

    for frame_file in frame_files:
        try:
            points = extract_pose_landmarks(str(frame_file))

            if skill_type == "attaque":
                check = is_attack_like_frame(points, dominant_hand)
                if not check["is_attack_like"]:
                    continue
            else:
                check = is_service_like_frame(points, dominant_hand)
                if not check["is_service_like"]:
                    continue

            arm_points = get_dominant_arm_points(points, dominant_hand)
            shoulder = arm_points["shoulder"]
            elbow = arm_points["elbow"]
            wrist = arm_points["wrist"]

            angle = calculate_angle(shoulder, elbow, wrist)

            candidates.append({
                "frame": frame_file.name,
                "angle": angle,
                "wrist_y": wrist["y"]
            })

        except Exception:
            continue

    if not candidates:
        return templates.TemplateResponse(
            request=request,
            name="analysis_summary.html",
            context={"error": "Aucune frame exploitable."}
        )

    best = max(candidates, key=lambda x: x["angle"])
    best_frame_name = best["frame"]

    annotated_path = detect_pose_on_image(
        image_path=str(Path("frames") / best_frame_name),
        output_dir="annotated_frames"
    )

    annotated_filename = Path(annotated_path).name

    points = extract_pose_landmarks(str(Path("frames") / best_frame_name))
    height_feedback = get_contact_height_feedback(points, dominant_hand)

    if skill_type == "service":
        feedbacks = get_service_feedback(best["angle"], best["wrist_y"])
    else:
        feedbacks = get_contact_feedback(best["angle"], best["wrist_y"], 0.5)

    pre_feedbacks = ["Analyse simplifiée de la préparation."]

    drills = get_recommended_drills(
        skill_type,
        best["angle"],
        height_feedback["level"],
        pre_feedbacks
    )

    verdict = "Analyse cohérente" if best["angle"] > 140 else "Geste à améliorer"
    if not latest_video:
     return templates.TemplateResponse(
        request=request,
        name="analysis_summary.html",
        context={"error": "Aucune vidéo disponible. Ajoute d’abord une vidéo."}
    )
    return templates.TemplateResponse(
        request=request,
        name="analysis_summary.html",
        context={
            "error": None,
            "dominant_hand": dominant_hand_label,
            "skill_type": skill_type,
            "frame": best_frame_name,
            "annotated": annotated_filename,
            "angle": round(best["angle"], 2),
            "height_feedback": height_feedback,
            "feedbacks": feedbacks,
            "drills": drills,
            "verdict": verdict,
        }
    )
@app.get("/compare-analyses")
def compare_analyses(request: Request):
    db: Session = SessionLocal()

    results = (
        db.query(VideoAnalysisResult)
        .order_by(VideoAnalysisResult.id.desc())
        .limit(2)
        .all()
    )

    db.close()

    if len(results) < 2:
        return templates.TemplateResponse(
            request=request,
            name="compare_analyses.html",
            context={"error": "Il faut au moins 2 analyses enregistrées pour comparer."}
        )

    current = results[0]
    previous = results[1]

    current_angle = float(current.arm_angle)
    previous_angle = float(previous.arm_angle)

    current_wrist_y = float(current.wrist_y)
    previous_wrist_y = float(previous.wrist_y)

    try:
        current_score = float(current.final_score)
        previous_score = float(previous.final_score)
    except Exception:
        current_score = 0.0
        previous_score = 0.0

    angle_diff = round(current_angle - previous_angle, 2)
    wrist_diff = round(previous_wrist_y - current_wrist_y, 3)
    score_diff = round(current_score - previous_score, 3)

    if angle_diff > 5:
        angle_feedback = "Ton bras semble mieux tendu qu’avant ✅"
    elif angle_diff < -5:
        angle_feedback = "Ton bras semble moins bien tendu qu’avant ⚠️"
    else:
        angle_feedback = "L’angle du bras est relativement stable."

    if wrist_diff > 0.03:
        height_feedback = "Le contact semble plus haut qu’avant ✅"
    elif wrist_diff < -0.03:
        height_feedback = "Le contact semble plus bas qu’avant ⚠️"
    else:
        height_feedback = "La hauteur du contact semble stable."

    if score_diff > 0.05:
        score_feedback = "Le score global est en progression ✅"
    elif score_diff < -0.05:
        score_feedback = "Le score global baisse sur cette comparaison ⚠️"
    else:
        score_feedback = "Le score global est stable."

    return templates.TemplateResponse(
        request=request,
        name="compare_analyses.html",
        context={
            "error": None,
            "current": current,
            "previous": previous,
            "angle_diff": angle_diff,
            "wrist_diff": wrist_diff,
            "score_diff": score_diff,
            "angle_feedback": angle_feedback,
            "height_feedback": height_feedback,
            "score_feedback": score_feedback,
        }
    )
@app.get("/coach-chat")
def coach_chat(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="coach_chat.html",
        context={"answer": None, "question": None}
    )
@app.post("/coach-chat")
def coach_chat_answer(request: Request, question: str = Form(...)):
    db: Session = SessionLocal()

    latest_video = (
        db.query(VideoUpload)
        .order_by(VideoUpload.id.desc())
        .first()
    )

    latest_analysis = (
        db.query(VideoAnalysisResult)
        .order_by(VideoAnalysisResult.id.desc())
        .first()
    )

    latest_stat = (
        db.query(DailyStat)
        .order_by(DailyStat.id.desc())
        .first()
    )

    latest_profile = (
        db.query(PlayerProfile)
        .order_by(PlayerProfile.id.desc())
        .first()
    )

    db.close()

    analysis_data = None
    if latest_analysis:
        analysis_data = {
            "arm_angle": latest_analysis.arm_angle,
            "wrist_y": latest_analysis.wrist_y,
            "verdict": latest_analysis.verdict,
        }

    stat_data = None
    if latest_stat:
        stat_data = {
            "energy_level": latest_stat.energy_level,
            "session_rating": latest_stat.session_rating,
        }

    skill_type = latest_video.skill_type if latest_video else "geste"
    dominant_hand = latest_profile.dominant_hand if latest_profile else "right"

    answer = generate_coach_answer(
        question=question,
        skill_type=skill_type,
        dominant_hand=dominant_hand,
        latest_analysis=analysis_data,
        latest_stat=stat_data,
    )

    return templates.TemplateResponse(
        request=request,
        name="coach_chat.html",
        context={
            "question": question,
            "answer": answer,
        }
    )
@app.get("/adaptive-plan")
def adaptive_plan(request: Request, available_time: int = 30):
    db: Session = SessionLocal()

    latest_video = (
        db.query(VideoUpload)
        .order_by(VideoUpload.id.desc())
        .first()
    )

    latest_stat = (
        db.query(DailyStat)
        .order_by(DailyStat.id.desc())
        .first()
    )

    db.close()

    skill_type = latest_video.skill_type if latest_video else "attaque"
    energy_level = latest_stat.energy_level if latest_stat else 6

    plan = generate_adaptive_training_plan(
        skill_type=skill_type,
        energy_level=energy_level,
        available_time=available_time
    )

    return templates.TemplateResponse(
        request=request,
        name="adaptive_plan.html",
        context={
            "skill_type": skill_type,
            "energy_level": energy_level,
            "available_time": available_time,
            "plan": plan,
        }
    )
@app.get("/extract-frames-page")
def extract_frames_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="extract_frames.html",
        context={"message": None}
    )
@app.post("/extract-frames-page")
def extract_frames_action(request: Request):
    db: Session = SessionLocal()

    latest_video = (
        db.query(VideoUpload)
        .order_by(VideoUpload.id.desc())
        .first()
    )

    db.close()

    if not latest_video:
        return templates.TemplateResponse(
            request=request,
            name="extract_frames.html",
            context={"message": "Aucune vidéo trouvée."}
        )

    try:
        saved_frames = extract_frames(
            video_path=latest_video.file_path,
            output_dir="frames",
            every_n_frames=1
        )

        message = f"{len(saved_frames)} images extraites avec succès."

    except Exception as e:
        message = f"Erreur : {str(e)}"

    return templates.TemplateResponse(
        request=request,
        name="extract_frames.html",
        context={"message": message}
    )
    db.add(new_video)
    db.commit()
    db.refresh(new_video)
    db.close()

    return RedirectResponse(url="/", status_code=303)