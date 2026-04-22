from sqlalchemy import Column, Integer, String, Text
from .db import Base


class PlayerProfile(Base):
    __tablename__ = "player_profiles"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    age = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    position = Column(String, nullable=False)
    dominant_hand = Column(String, nullable=False)

class VideoAnalysisResult(Base):
    __tablename__ = "video_analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    video_filename = Column(String, nullable=False)
    dominant_hand = Column(String, nullable=False)
    selected_frame = Column(String, nullable=False)
    arm_angle = Column(String, nullable=False)
    wrist_y = Column(String, nullable=False)
    final_score = Column(String, nullable=False)
    verdict = Column(Text, nullable=False)
    created_at = Column(String, nullable=False)


class DailyStat(Base):
    __tablename__ = "daily_stats"

    id = Column(Integer, primary_key=True, index=True)
    energy_level = Column(Integer, nullable=False)
    serves_done = Column(Integer, nullable=False)
    attacks_done = Column(Integer, nullable=False)
    session_rating = Column(Integer, nullable=False)
    notes = Column(Text, nullable=True)


class VideoUpload(Base):
    __tablename__ = "video_uploads"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    skill_type = Column(String, nullable=False)
    notes = Column(Text, nullable=True)
    uploaded_at = Column(String, nullable=False)