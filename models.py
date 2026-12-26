# -*- coding: utf-8 -*-
"""
models.py  --  SQLAlchemy ORM models for Smart Classroom AI
============================================================
Tables
  Teacher          : teaching staff records
  Subject          : course / subject catalogue
  Timetable        : recurring schedule slots (teacher × subject × day/time)
  SessionLog       : one live-session recording (may be linked to a Timetable)
  AttendanceRecord : one student present-mark per SessionLog
  MetricsLog       : one classroom-aggregate snapshot per SessionLog
"""

from datetime import datetime
from extensions import db


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------
class Teacher(db.Model):
    __tablename__ = "teachers"

    id         = db.Column(db.Integer,     primary_key=True)
    name       = db.Column(db.String(100), nullable=False)
    email      = db.Column(db.String(120), unique=True, nullable=False)
    department = db.Column(db.String(100), default="")

    timetables = db.relationship("Timetable",   back_populates="teacher", lazy="dynamic")
    sessions   = db.relationship("SessionLog",  back_populates="teacher", lazy="dynamic")

    def to_dict(self):
        return {"id": self.id, "name": self.name,
                "email": self.email, "department": self.department}


# ---------------------------------------------------------------------------
# Subject
# ---------------------------------------------------------------------------
class Subject(db.Model):
    __tablename__ = "subjects"

    id   = db.Column(db.Integer,    primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    code = db.Column(db.String(20),  unique=True, nullable=False)

    timetables = db.relationship("Timetable",  back_populates="subject", lazy="dynamic")
    sessions   = db.relationship("SessionLog", back_populates="subject", lazy="dynamic")

    def to_dict(self):
        return {"id": self.id, "name": self.name, "code": self.code}


# ---------------------------------------------------------------------------
# Timetable  (recurring weekly slot)
# ---------------------------------------------------------------------------
class Timetable(db.Model):
    __tablename__ = "timetable"

    id          = db.Column(db.Integer,    primary_key=True)
    teacher_id  = db.Column(db.Integer,    db.ForeignKey("teachers.id"), nullable=False)
    subject_id  = db.Column(db.Integer,    db.ForeignKey("subjects.id"), nullable=False)
    day_of_week = db.Column(db.String(10), nullable=False)   # e.g. "Monday"
    start_time  = db.Column(db.String(8),  nullable=False)   # "HH:MM"
    end_time    = db.Column(db.String(8),  nullable=False)
    room        = db.Column(db.String(50), default="")

    teacher = db.relationship("Teacher", back_populates="timetables")
    subject = db.relationship("Subject", back_populates="timetables")

    def to_dict(self):
        return {
            "id":          self.id,
            "teacher_id":  self.teacher_id,
            "teacher":     self.teacher.name if self.teacher else None,
            "subject_id":  self.subject_id,
            "subject":     self.subject.name if self.subject else None,
            "subject_code": self.subject.code if self.subject else None,
            "day_of_week": self.day_of_week,
            "start_time":  self.start_time,
            "end_time":    self.end_time,
            "room":        self.room,
        }


# ---------------------------------------------------------------------------
# SessionLog  (one live recording of a class)
# ---------------------------------------------------------------------------
class SessionLog(db.Model):
    __tablename__ = "session_logs"

    id            = db.Column(db.Integer,  primary_key=True)
    timetable_id  = db.Column(db.Integer,  db.ForeignKey("timetable.id"), nullable=True)
    teacher_id    = db.Column(db.Integer,  db.ForeignKey("teachers.id"),  nullable=True)
    subject_id    = db.Column(db.Integer,  db.ForeignKey("subjects.id"),  nullable=True)
    started_at    = db.Column(db.DateTime, default=datetime.now, nullable=False)
    ended_at      = db.Column(db.DateTime, nullable=True)
    notes         = db.Column(db.Text,     default="")
    # Everyone enrolled when the class took place, as JSON. Kept per session so
    # old absent lists stay correct when students join or leave later.
    roster        = db.Column(db.Text,     default="[]")

    teacher    = db.relationship("Teacher",   back_populates="sessions")
    subject    = db.relationship("Subject",   back_populates="sessions")
    timetable  = db.relationship("Timetable")
    attendance = db.relationship("AttendanceRecord", back_populates="session",
                                 lazy="dynamic", cascade="all, delete-orphan")
    metrics    = db.relationship("MetricsLog",       back_populates="session",
                                 lazy="dynamic", cascade="all, delete-orphan")

    @property
    def duration_seconds(self):
        if self.ended_at and self.started_at:
            return int((self.ended_at - self.started_at).total_seconds())
        return None

    def to_dict(self):
        return {
            "id":              self.id,
            "timetable_id":    self.timetable_id,
            "teacher_id":      self.teacher_id,
            "teacher":         self.teacher.name  if self.teacher  else "—",
            "subject_id":      self.subject_id,
            "subject":         self.subject.name  if self.subject  else "—",
            "subject_code":    self.subject.code  if self.subject  else "—",
            "started_at":      self.started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "ended_at":        self.ended_at.strftime("%Y-%m-%d %H:%M:%S") if self.ended_at else None,
            "duration_seconds": self.duration_seconds,
            "notes":           self.notes,
        }


# ---------------------------------------------------------------------------
# AttendanceRecord  (one student marked present in a session)
# ---------------------------------------------------------------------------
class AttendanceRecord(db.Model):
    __tablename__ = "attendance_records"

    id              = db.Column(db.Integer,    primary_key=True)
    session_log_id  = db.Column(db.Integer,    db.ForeignKey("session_logs.id"), nullable=False)
    student_name    = db.Column(db.String(100), nullable=False)
    student_prn     = db.Column(db.String(30),  nullable=False)
    student_roll_no = db.Column(db.String(30),  default="")
    marked_at       = db.Column(db.DateTime,    default=datetime.now)

    session = db.relationship("SessionLog", back_populates="attendance")

    def to_dict(self):
        return {
            "id":           self.id,
            "session_log_id": self.session_log_id,
            "name":         self.student_name,
            "prn":          self.student_prn,
            "roll_no":      self.student_roll_no,
            "marked_at":    self.marked_at.strftime("%Y-%m-%d %H:%M:%S"),
        }


# ---------------------------------------------------------------------------
# MetricsLog  (one classroom-aggregate snapshot, logged every N frames)
# ---------------------------------------------------------------------------
class MetricsLog(db.Model):
    __tablename__ = "metrics_logs"

    id             = db.Column(db.Integer,  primary_key=True)
    session_log_id = db.Column(db.Integer,  db.ForeignKey("session_logs.id"), nullable=False)
    timestamp      = db.Column(db.DateTime, default=datetime.now)
    ear            = db.Column(db.Float,    default=0.0)
    yaw            = db.Column(db.Float,    default=0.0)
    pitch          = db.Column(db.Float,    default=0.0)
    roll           = db.Column(db.Float,    default=0.0)
    focus_score    = db.Column(db.Float,    default=0.0)
    status         = db.Column(db.String(20), default="")
    emotion        = db.Column(db.String(20), default="")
    boredom        = db.Column(db.Float,    default=0.0)
    face_count     = db.Column(db.Integer,  default=0)
    phone_alerts   = db.Column(db.Integer,  default=0)

    session = db.relationship("SessionLog", back_populates="metrics")

    def to_dict(self):
        return {
            "timestamp":   self.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "ear":         self.ear,
            "yaw":         self.yaw,
            "pitch":       self.pitch,
            "roll":        self.roll,
            "focus_score": self.focus_score,
            "status":      self.status,
            "emotion":     self.emotion,
            "boredom":     self.boredom,
            "face_count":  self.face_count,
            "phone_alerts": self.phone_alerts,
        }
