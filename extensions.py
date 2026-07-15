# -*- coding: utf-8 -*-
"""
extensions.py  --  Shared Flask extension instances
====================================================
Keeping the db object here (instead of inside app.py or models.py)
breaks the circular import between app.py <-> models.py.
"""
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
