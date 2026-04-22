from pathlib import Path
import cv2
import mediapipe as mp


mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def detect_pose_on_image(image_path: str, output_dir: str) -> str:
    image_file = Path(image_path)
    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_file))
    if image is None:
        raise ValueError(f"Impossible de lire l'image : {image_file}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            raise ValueError(f"Aucun corps détecté dans l'image : {image_file.name}")

        annotated_image = image.copy()

        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        output_path = output_folder / f"annotated_{image_file.name}"
        cv2.imwrite(str(output_path), annotated_image)

    return str(output_path)
def extract_pose_landmarks(image_path: str) -> dict:
    import cv2
    import mediapipe as mp

    mp_pose = mp.solutions.pose

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True) as pose:
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            raise ValueError("Aucun corps détecté.")

        landmarks = {}

        for i, lm in enumerate(results.pose_landmarks.landmark):
            landmarks[i] = {
                "x": lm.x,
                "y": lm.y,
                "z": lm.z,
                "visibility": lm.visibility
            }

    return landmarks
import math


def calculate_angle(a: dict, b: dict, c: dict) -> float:
    """
    Calcule l'angle ABC en degrés.
    a, b, c sont des points avec x et y.
    b est le point central de l'angle.
    """
    ab_x = a["x"] - b["x"]
    ab_y = a["y"] - b["y"]

    cb_x = c["x"] - b["x"]
    cb_y = c["y"] - b["y"]

    dot_product = ab_x * cb_x + ab_y * cb_y
    norm_ab = math.sqrt(ab_x ** 2 + ab_y ** 2)
    norm_cb = math.sqrt(cb_x ** 2 + cb_y ** 2)

    if norm_ab == 0 or norm_cb == 0:
        raise ValueError("Impossible de calculer l'angle avec des points confondus.")

    cos_angle = dot_product / (norm_ab * norm_cb)

    # sécurité pour éviter les erreurs numériques
    cos_angle = max(-1.0, min(1.0, cos_angle))

    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)

    return round(angle_deg, 2)
def get_right_arm_angle_from_image(image_path: str) -> float:
    points = extract_pose_landmarks(image_path)

    right_shoulder = points[12]
    right_elbow = points[14]
    right_wrist = points[16]

    angle = calculate_angle(
        right_shoulder,
        right_elbow,
        right_wrist
    )

    return angle
def get_left_arm_angle_from_image(image_path: str) -> float:
    points = extract_pose_landmarks(image_path)

    left_shoulder = points[11]
    left_elbow = points[13]
    left_wrist = points[15]

    angle = calculate_angle(
        left_shoulder,
        left_elbow,
        left_wrist
    )

    return angle
def is_right_arm_visible(points: dict, threshold: float = 0.7) -> bool:
    right_shoulder = points[12]
    right_elbow = points[14]
    right_wrist = points[16]

    return (
        right_shoulder["visibility"] >= threshold
        and right_elbow["visibility"] >= threshold
        and right_wrist["visibility"] >= threshold
    )


def is_left_arm_visible(points: dict, threshold: float = 0.7) -> bool:
    left_shoulder = points[11]
    left_elbow = points[13]
    left_wrist = points[15]

    return (
        left_shoulder["visibility"] >= threshold
        and left_elbow["visibility"] >= threshold
        and left_wrist["visibility"] >= threshold
    )


def get_right_arm_angle_from_image_if_visible(image_path: str, threshold: float = 0.7) -> float:
    points = extract_pose_landmarks(image_path)

    if not is_right_arm_visible(points, threshold=threshold):
        raise ValueError("Bras droit pas assez visible sur cette frame.")

    right_shoulder = points[12]
    right_elbow = points[14]
    right_wrist = points[16]

    return calculate_angle(right_shoulder, right_elbow, right_wrist)


def get_left_arm_angle_from_image_if_visible(image_path: str, threshold: float = 0.7) -> float:
    points = extract_pose_landmarks(image_path)

    if not is_left_arm_visible(points, threshold=threshold):
        raise ValueError("Bras gauche pas assez visible sur cette frame.")

    left_shoulder = points[11]
    left_elbow = points[13]
    left_wrist = points[15]

    return calculate_angle(left_shoulder, left_elbow, left_wrist)
def get_arm_feedback(angle: float) -> dict:
    if angle > 165:
        return {
            "level": "excellent",
            "message": "Très bonne extension du bras 💪"
        }

    elif angle > 150:
        return {
            "level": "correct",
            "message": "Bonne extension, mais peut être améliorée 👍"
        }

    else:
        return {
            "level": "bad",
            "message": "Bras trop fléchi, manque d’extension ⚠️"
        }
def translate_hand(hand: str) -> str:
    if hand == "left":
        return "Gaucher"
    else:
        return "Droitier"
def find_max_velocity_frame(angles: list) -> int:
     """
     Retourne l'index de la frame où la variation d'angle est maximale
     """
     max_diff = 0
     max_index = 0

     for i in range(1, len(angles)):
        diff = abs(angles[i] - angles[i - 1])

        if diff > max_diff:
            max_diff = diff
            max_index = i

     return max_index
def get_dominant_arm_points(points: dict, dominant_hand: str) -> dict:
    if dominant_hand == "right":
        return {
            "shoulder": points[12],
            "elbow": points[14],
            "wrist": points[16],
        }
    else:
        return {
            "shoulder": points[11],
            "elbow": points[13],
            "wrist": points[15],
        }


def compute_contact_candidate_score(
    current_angle: float,
    previous_angle: float | None,
    wrist_y: float,
    shoulder_visibility: float,
    elbow_visibility: float,
    wrist_visibility: float,
) -> dict:
    """
    Score simple de probabilité de contact.
    Plus le score est élevé, plus la frame est intéressante.
    """

    angle_score = min(current_angle / 180.0, 1.0)

    if previous_angle is None:
        velocity_score = 0.0
    else:
        angle_diff = abs(current_angle - previous_angle)
        velocity_score = min(angle_diff / 40.0, 1.0)

    # plus le poignet est haut, plus y est petit
    wrist_height_score = 1.0 - wrist_y
    wrist_height_score = max(0.0, min(wrist_height_score, 1.0))

    visibility_score = (
        shoulder_visibility + elbow_visibility + wrist_visibility
    ) / 3.0

    final_score = (
        0.40 * angle_score
        + 0.30 * velocity_score
        + 0.20 * wrist_height_score
        + 0.10 * visibility_score
    )

    return {
        "angle_score": round(angle_score, 3),
        "velocity_score": round(velocity_score, 3),
        "wrist_height_score": round(wrist_height_score, 3),
        "visibility_score": round(visibility_score, 3),
        "final_score": round(final_score, 3),
    }
def get_contact_feedback(angle: float, wrist_y: float, velocity_score: float) -> list:
    feedbacks = []

    # Extension
    if angle > 165:
        feedbacks.append("Très bonne extension du bras 💪")
    elif angle > 150:
        feedbacks.append("Bonne extension, mais peut être améliorée 👍")
    else:
        feedbacks.append("Bras trop fléchi, manque d’extension ⚠️")

    # Hauteur du contact
    if wrist_y < 0.4:
        feedbacks.append("Contact haut, très bon point 🔝")
    elif wrist_y < 0.6:
        feedbacks.append("Contact correct, mais pourrait être plus haut")
    else:
        feedbacks.append("Contact trop bas, pense à frapper plus haut ⚠️")

    # Dynamique
    if velocity_score > 0.6:
        feedbacks.append("Bonne explosivité du bras ⚡")
    elif velocity_score > 0.3:
        feedbacks.append("Geste correct mais manque de vitesse")
    else:
        feedbacks.append("Manque d’explosivité dans le geste ⚠️")

    return feedbacks
def is_attack_like_frame(
    points: dict,
    dominant_hand: str,
    min_angle: float = 140.0,
    visibility_threshold: float = 0.7
) -> dict:
    arm_points = get_dominant_arm_points(points, dominant_hand)

    shoulder = arm_points["shoulder"]
    elbow = arm_points["elbow"]
    wrist = arm_points["wrist"]

    if (
        shoulder["visibility"] < visibility_threshold
        or elbow["visibility"] < visibility_threshold
        or wrist["visibility"] < visibility_threshold
    ):
        return {
            "is_attack_like": False,
            "reason": "Visibilité insuffisante"
        }

    angle = calculate_angle(shoulder, elbow, wrist)

    wrist_above_shoulder = wrist["y"] < shoulder["y"]
    arm_extended_enough = angle >= min_angle

    is_valid = wrist_above_shoulder and arm_extended_enough

    return {
        "is_attack_like": is_valid,
        "reason": "OK" if is_valid else "Pas une posture d'attaque",
        "angle": round(angle, 2),
        "wrist_y": round(wrist["y"], 3),
        "shoulder_y": round(shoulder["y"], 3),
        "wrist_above_shoulder": wrist_above_shoulder,
        "arm_extended_enough": arm_extended_enough,
    }
def refine_contact_frame_forward(
    frame_files: list,
    start_index: int,
    dominant_hand: str,
    max_offset: int = 2,
    visibility_threshold: float = 0.7,
    min_angle: float = 135.0,
) -> dict | None:
    """
    Cherche une meilleure frame de contact en regardant la frame candidate
    et quelques frames après.
    """
    best_result = None

    end_index = min(start_index + max_offset, len(frame_files) - 1)

    for i in range(start_index, end_index + 1):
        frame_file = frame_files[i]

        try:
            points = extract_pose_landmarks(str(frame_file))
            arm_points = get_dominant_arm_points(points, dominant_hand)

            shoulder = arm_points["shoulder"]
            elbow = arm_points["elbow"]
            wrist = arm_points["wrist"]

            if (
                shoulder["visibility"] < visibility_threshold
                or elbow["visibility"] < visibility_threshold
                or wrist["visibility"] < visibility_threshold
            ):
                continue

            angle = calculate_angle(shoulder, elbow, wrist)

            if angle < min_angle:
                continue

            # poignet haut = y petit
            wrist_height_score = 1.0 - wrist["y"]
            wrist_height_score = max(0.0, min(wrist_height_score, 1.0))

            angle_score = min(angle / 180.0, 1.0)

            local_score = 0.6 * wrist_height_score + 0.4 * angle_score

            current = {
                "frame_index": i,
                "frame_name": frame_file.name,
                "angle": round(angle, 2),
                "wrist_y": round(wrist["y"], 3),
                "shoulder_y": round(shoulder["y"], 3),
                "local_score": round(local_score, 3),
            }

            if best_result is None or current["local_score"] > best_result["local_score"]:
                best_result = current

        except Exception:
            continue

    return best_result
def get_pre_contact_feedback(angles: list[float]) -> list[str]:
    feedbacks = []

    if len(angles) < 2:
        return ["Pas assez de données pour analyser la préparation du geste."]

    first_angle = angles[0]
    last_angle = angles[-1]
    angle_gain = last_angle - first_angle

    if angle_gain > 20:
        feedbacks.append("La montée du bras avant le contact est nette et progressive 👍")
    elif angle_gain > 5:
        feedbacks.append("La préparation du bras existe, mais pourrait être plus marquée.")
    else:
        feedbacks.append("Le bras semble peu évoluer avant le contact : préparation possiblement tardive ⚠️")

    if last_angle > 150:
        feedbacks.append("Le bras est déjà bien ouvert juste avant le contact 💪")
    else:
        feedbacks.append("Le bras reste encore trop fermé juste avant le contact ⚠️")

    angle_variation = max(angles) - min(angles)

    if angle_variation < 8:
        feedbacks.append("Le mouvement paraît assez figé avant le contact.")
    elif angle_variation < 25:
        feedbacks.append("Le mouvement avant contact paraît relativement contrôlé.")
    else:
        feedbacks.append("Le mouvement avant contact est ample et dynamique ⚡")

    return feedbacks
def get_visibility_average_for_dominant_arm(points: dict, dominant_hand: str) -> float:
    arm_points = get_dominant_arm_points(points, dominant_hand)

    shoulder = arm_points["shoulder"]
    elbow = arm_points["elbow"]
    wrist = arm_points["wrist"]

    avg_visibility = (
        shoulder["visibility"] + elbow["visibility"] + wrist["visibility"]
    ) / 3.0

    return round(avg_visibility, 3)
def is_service_like_frame(
    points: dict,
    dominant_hand: str,
    min_angle: float = 150.0,
    visibility_threshold: float = 0.7
) -> dict:
    arm_points = get_dominant_arm_points(points, dominant_hand)

    shoulder = arm_points["shoulder"]
    elbow = arm_points["elbow"]
    wrist = arm_points["wrist"]

    if (
        shoulder["visibility"] < visibility_threshold
        or elbow["visibility"] < visibility_threshold
        or wrist["visibility"] < visibility_threshold
    ):
        return {
            "is_service_like": False,
            "reason": "Visibilité insuffisante"
        }

    angle = calculate_angle(shoulder, elbow, wrist)

    wrist_above_shoulder = wrist["y"] < shoulder["y"]
    arm_extended_enough = angle >= min_angle

    is_valid = wrist_above_shoulder and arm_extended_enough

    return {
        "is_service_like": is_valid,
        "reason": "OK" if is_valid else "Pas une posture de service",
        "angle": round(angle, 2),
        "wrist_y": round(wrist["y"], 3),
        "shoulder_y": round(shoulder["y"], 3),
        "wrist_above_shoulder": wrist_above_shoulder,
        "arm_extended_enough": arm_extended_enough,
    }
def get_service_feedback(angle: float, wrist_y: float) -> list[str]:
    feedbacks = []

    if angle > 165:
        feedbacks.append("Très bonne extension du bras au service 💪")
    elif angle > 150:
        feedbacks.append("Bonne extension du bras au service, mais tu peux encore gagner en amplitude.")
    else:
        feedbacks.append("Bras trop fléchi sur la frappe de service ⚠️")

    if wrist_y < 0.35:
        feedbacks.append("Contact haut au service, très bon point 🔝")
    elif wrist_y < 0.5:
        feedbacks.append("Hauteur de contact correcte au service.")
    else:
        feedbacks.append("Contact de service trop bas : essaie de frapper plus haut ⚠️")

    return feedbacks
def get_pre_service_feedback(angles: list[float]) -> list[str]:
    feedbacks = []

    if len(angles) < 2:
        return ["Pas assez de données pour analyser la préparation du service."]

    first_angle = angles[0]
    last_angle = angles[-1]
    angle_gain = last_angle - first_angle

    if angle_gain > 20:
        feedbacks.append("La montée du bras au service paraît nette et progressive 👍")
    elif angle_gain > 5:
        feedbacks.append("La préparation du bras au service existe, mais pourrait être plus marquée.")
    else:
        feedbacks.append("Le bras semble peu évoluer avant la frappe de service : préparation possiblement tardive ⚠️")

    if last_angle > 150:
        feedbacks.append("Le bras est déjà bien ouvert juste avant la frappe du service 💪")
    else:
        feedbacks.append("Le bras semble encore trop fermé juste avant la frappe du service ⚠️")

    angle_variation = max(angles) - min(angles)

    if angle_variation < 8:
        feedbacks.append("Le mouvement avant la frappe paraît assez figé.")
    elif angle_variation < 25:
        feedbacks.append("La préparation du service paraît relativement contrôlée.")
    else:
        feedbacks.append("La préparation du service paraît ample et dynamique ⚡")

    return feedbacks
def get_contact_height_feedback(points: dict, dominant_hand: str) -> dict:
    arm_points = get_dominant_arm_points(points, dominant_hand)

    shoulder = arm_points["shoulder"]
    wrist = arm_points["wrist"]
    nose = points[0]

    wrist_y = wrist["y"]
    shoulder_y = shoulder["y"]
    nose_y = nose["y"]

    if wrist_y < nose_y:
        level = "very_high"
        message = "Contact très haut, au-dessus du niveau de la tête 🔝"
    elif wrist_y < (nose_y + shoulder_y) / 2:
        level = "high"
        message = "Contact haut, bon point 👍"
    elif wrist_y < shoulder_y:
        level = "medium"
        message = "Contact correct, mais pourrait être plus haut."
    else:
        level = "low"
        message = "Contact trop bas par rapport à l’épaule ⚠️"

    return {
        "level": level,
        "message": message,
        "wrist_y": round(wrist_y, 3),
        "shoulder_y": round(shoulder_y, 3),
        "nose_y": round(nose_y, 3),
    }
def get_recommended_drills(
    skill_type: str,
    angle: float,
    height_level: str,
    pre_feedbacks: list[str]
) -> list[dict]:
    drills = []

    if skill_type == "attaque":
        if angle < 150:
            drills.append({
                "title": "Frappe bras tendu sans saut",
                "reason": "Améliorer l’extension du bras sur l’attaque.",
                "description": "Place-toi proche du filet et effectue 3 séries de 10 frappes contrôlées en cherchant un bras complètement tendu au contact."
            })

        if height_level in ["low", "medium"]:
            drills.append({
                "title": "Contact haut sur balle tenue",
                "reason": "Augmenter la hauteur de contact en attaque.",
                "description": "Demande à quelqu’un de tenir ou lancer une balle haute, puis frappe en cherchant un contact le plus haut possible, sans forcer la puissance."
            })

        if any("tardive" in fb.lower() or "peu évoluer" in fb.lower() for fb in pre_feedbacks):
            drills.append({
                "title": "Armé précoce à vide",
                "reason": "Mieux préparer le bras avant la frappe.",
                "description": "Réalise 3 séries de 8 approches sans ballon en mettant l’accent sur un armé précoce et fluide du bras dominant."
            })

    elif skill_type == "service":
        if angle < 150:
            drills.append({
                "title": "Service bras tendu à vitesse réduite",
                "reason": "Gagner en extension du bras au service.",
                "description": "Effectue 4 séries de 8 services à intensité modérée en cherchant un bras bien allongé au moment de la frappe."
            })

        if height_level in ["low", "medium"]:
            drills.append({
                "title": "Contact haut sur lancer contrôlé",
                "reason": "Frapper le service plus haut.",
                "description": "Travaille le lancer puis la frappe en cherchant un point de contact plus haut, avec 3 séries de 10 répétitions."
            })

        if any("tardive" in fb.lower() or "peu évoluer" in fb.lower() for fb in pre_feedbacks):
            drills.append({
                "title": "Montée de bras au service sans balle",
                "reason": "Améliorer la préparation du service.",
                "description": "Réalise 3 séries de 10 gestes de service sans ballon en accentuant la montée progressive et complète du bras."
            })

    if not drills:
        drills.append({
            "title": "Répétitions techniques contrôlées",
            "reason": "Consolider la qualité du geste détecté.",
            "description": "Effectue une courte séance technique avec 20 répétitions propres du geste, en privilégiant la régularité et la précision."
        })

    return drills[:3]
def generate_coach_answer(
    question: str,
    skill_type: str,
    dominant_hand: str,
    latest_analysis: dict | None,
    latest_stat: dict | None,
) -> str:
    question_lower = question.lower()

    if latest_analysis is None:
        return "Je n’ai pas encore assez de données vidéo pour te répondre précisément. Analyse d’abord une vidéo récente."

    angle = float(latest_analysis.get("arm_angle", 0))
    wrist_y = float(latest_analysis.get("wrist_y", 1))
    verdict = latest_analysis.get("verdict", "")

    energy_text = ""
    if latest_stat is not None:
        energy = latest_stat.get("energy_level")
        rating = latest_stat.get("session_rating")

        if energy is not None:
            if energy <= 4:
                energy_text = " Ton niveau d’énergie est assez bas en ce moment, donc privilégie une séance courte et technique."
            elif energy >= 8:
                energy_text = " Ton niveau d’énergie semble bon, tu peux supporter une séance plus exigeante."

        if rating is not None and rating <= 5:
            energy_text += " Ta note de séance récente est basse, donc concentre-toi sur la qualité plutôt que sur le volume."

    if "priorité" in question_lower or "corriger" in question_lower:
        if angle < 150:
            return f"Ta priorité actuelle est d’améliorer l’extension de ton bras dominant sur le geste de {skill_type}.{energy_text}"
        elif wrist_y > 0.5:
            return f"Ta priorité actuelle est d’augmenter la hauteur de contact sur le {skill_type}.{energy_text}"
        else:
            return f"Ta priorité actuelle est de stabiliser ton geste de {skill_type} pour le rendre plus régulier.{energy_text}"

    if "service" in question_lower:
        return f"Sur ton service, je regarderais surtout la hauteur de contact et l’extension du bras. Verdict actuel : {verdict}.{energy_text}"

    if "attaque" in question_lower:
        return f"Sur ton attaque, je regarderais surtout l’ouverture du bras et le moment de frappe. Verdict actuel : {verdict}.{energy_text}"

    if "semaine" in question_lower or "entraînement" in question_lower:
        return f"Pour cette semaine, je te conseille 2 à 3 séances courtes centrées sur le {skill_type}, avec priorité à la qualité du geste et à la répétition propre.{energy_text}"

    if "pourquoi" in question_lower:
        return f"Je base ma réponse sur ta dernière analyse vidéo : angle du bras = {angle}°, hauteur du poignet = {wrist_y}, verdict = {verdict}.{energy_text}"

    return f"D’après ta dernière analyse, ton geste de {skill_type} doit surtout être travaillé sur la qualité technique, la hauteur de contact et la régularité.{energy_text}"
def generate_adaptive_training_plan(
    skill_type: str,
    energy_level: int | None,
    available_time: int | None
 ) -> list[str]:
    plan = []

    if energy_level is None:
        energy_level = 6
    if available_time is None:
        available_time = 30

    if energy_level <= 4:
        intensity = "low"
    elif energy_level <= 7:
        intensity = "medium"
    else:
        intensity = "high"

    if available_time <= 20:
        duration_mode = "short"
    elif available_time <= 45:
        duration_mode = "medium"
    else:
        duration_mode = "long"

    plan.append("5 min : échauffement articulaire et mobilité")

    if skill_type == "service":
        if intensity == "low":
            plan.append("8 min : lancers contrôlés et travail du contact haut")
            plan.append("5 min : services à intensité réduite en cherchant un bras bien tendu")
        elif intensity == "medium":
            plan.append("12 min : séries de services placés")
            plan.append("10 min : travail du lancer + contact haut")
        else:
            plan.append("15 min : séries de services puissants mais contrôlés")
            plan.append("10 min : alternance précision / puissance")
    else:
        if intensity == "low":
            plan.append("8 min : armé à vide et montée de bras contrôlée")
            plan.append("5 min : frappes techniques sans recherche de puissance")
        elif intensity == "medium":
            plan.append("12 min : approches + frappes contrôlées")
            plan.append("10 min : travail du contact haut")
        else:
            plan.append("15 min : séquences d’attaque complètes")
            plan.append("10 min : travail explosif du bras dominant")

    if duration_mode == "medium":
        plan.append("8 min : répétitions techniques ciblées")
    elif duration_mode == "long":
        plan.append("12 min : répétitions techniques ciblées")
        plan.append("10 min : bloc complémentaire de régularité")

    plan.append("5 min : retour au calme et étirements légers")

    return plan
def detect_skill_type_from_frames(frame_files, dominant_hand: str) -> str:
    attack_score = 0
    service_score = 0

    for frame_file in frame_files[:20]:  # analyse des premières frames
        try:
            points = extract_pose_landmarks(str(frame_file))
            arm = get_dominant_arm_points(points, dominant_hand)

            shoulder = arm["shoulder"]
            elbow = arm["elbow"]
            wrist = arm["wrist"]

            if (
                shoulder["visibility"] < 0.6
                or elbow["visibility"] < 0.6
                or wrist["visibility"] < 0.6
            ):
                continue

            angle = calculate_angle(shoulder, elbow, wrist)

            # heuristique simple
            if wrist["y"] < shoulder["y"] and angle > 150:
                service_score += 1
            elif angle > 120:
                attack_score += 1

        except Exception:
            continue

    if service_score > attack_score:
        return "service"
    else:
        return "attaque"
    import math


def compute_wrist_motion_score(
    previous_wrist: dict | None,
    current_wrist: dict
) -> float:
    """
    Calcule un score simple de mouvement du poignet entre deux frames.
    """
    if previous_wrist is None:
        return 0.0

    dx = current_wrist["x"] - previous_wrist["x"]
    dy = current_wrist["y"] - previous_wrist["y"]

    distance = math.sqrt(dx**2 + dy**2)

    # normalisation simple
    motion_score = min(distance / 0.08, 1.0)

    return round(motion_score, 3)
def compute_enhanced_contact_score(
    angle: float,
    wrist_y: float,
    wrist_motion_score: float,
    shoulder_visibility: float,
    elbow_visibility: float,
    wrist_visibility: float,
) -> dict:
    angle_score = min(angle / 180.0, 1.0)

    wrist_height_score = 1.0 - wrist_y
    wrist_height_score = max(0.0, min(wrist_height_score, 1.0))

    visibility_score = (
        shoulder_visibility + elbow_visibility + wrist_visibility
    ) / 3.0

    final_score = (
        0.35 * angle_score
        + 0.25 * wrist_height_score
        + 0.30 * wrist_motion_score
        + 0.10 * visibility_score
    )

    return {
        "angle_score": round(angle_score, 3),
        "wrist_height_score": round(wrist_height_score, 3),
        "wrist_motion_score": round(wrist_motion_score, 3),
        "visibility_score": round(visibility_score, 3),
        "final_score": round(final_score, 3),
    }