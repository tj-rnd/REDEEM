"""Shared desktop styles, file-dialog filters and numeric locale."""

ISMRMRD_FILTER = "ISMRMRD HDF5 (*.h5 *.hdf5)"
ACQUISITION_FILTER = "MRD acquisitions (*.h5 *.hdf5 *.mrd);;" + ISMRMRD_FILTER + ";;MRD2 binary (*.mrd)"
HDF5_SETUP_FILTER = "Correction setup (*.h5 *.hdf5)"

def set_numeric_locale():
    """Use a decimal point for REDEEM's Qt numeric display and input."""
    from PySide6.QtCore import QLocale

    locale = QLocale.c()
    locale.setNumberOptions(QLocale.OmitGroupSeparator | QLocale.RejectGroupSeparator)
    QLocale.setDefault(locale)


STYLE = """
QMainWindow, QDialog, QScrollArea { background: #f7f6f2; }
QLabel, QCheckBox, QPushButton { color: #20292c; font-size: 13px; }
QLabel#section { font-size: 15px; font-weight: 650; }
QLabel#stageCaption { color: #394b4b; font-size: 13px; font-weight: 650; }
QLabel#muted { color: #566568; }
QFrame#card { background: #ffffff; border: 1px solid #dce3e0; border-radius: 8px; }
QLabel#viewerDrop { background: #edf3ef; border: 1px dashed #83aaa2; border-radius: 6px; color: #2d615a; }
QPushButton { background: #ffffff; border: 1px solid #cbd6d2; border-radius: 6px; padding: 6px 12px; }
QPushButton:hover { background: #e9f5f1; border-color: #0f766e; }
QPushButton:focus { border-color: #0f766e; }
QPushButton:disabled { background: #eff1ef; color: #606d6b; border-color: #dce3e0; }
QPushButton#removeTile { padding: 0; font-size: 17px; }
QPushButton#gettingStarted { background: #e2f2ed; color: #154942; border-color: #8bb8ab; font-weight: 650; }
QPushButton#gettingStarted:hover { background: #d3eee4; border-color: #0f766e; }
QPushButton#gettingStarted:focus { border-color: #0f766e; }
QPushButton[terminal="true"] { background: transparent; border: 1px solid transparent; padding: 2px 4px; color: #244946; }
QPushButton[terminal="true"]:hover { background: transparent; border-color: transparent; color: #0f766e; }
QPushButton[terminal="true"]:focus { background: transparent; border: 1px dotted #0f766e; }
QPushButton[terminal="true"]:disabled { background: transparent; border-color: transparent; color: #667674; }
QPushButton#reBlock { background: #e8f4ef; border: 1px solid #0f766e; padding: 0 0 4px; color: #154942; font-size: 42px; font-weight: 750; }
QPushButton#reBlock:hover, QPushButton#reBlock:focus { background: #d3eee4; border: 2px solid #0f766e; }
QPushButton#reBlock:disabled { background: #f0f3ef; border: 1px solid #a2b5ac; color: #44615a; }
QLabel#plannedBlock { background: #eef0ec; color: #546567; border: 1px solid #ccd6d0; border-radius: 6px; font-size: 19px; font-weight: 700; }
QProgressBar { background: #e7eeeb; border: 0; border-radius: 2px; }
QProgressBar::chunk { background: #0f766e; }
QSlider::groove:horizontal { background: #d8e3df; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #0f766e; width: 13px; margin: -5px 0; border-radius: 6px; }
"""
