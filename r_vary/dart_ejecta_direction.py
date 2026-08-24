import numpy as np

""" 2022-Sep-26 23:14:24.1830 UTC (moment of the impact)
 *  (https://ssd.jpl.nasa.gov/horizons/app.html#/) 
 *  Coordinate Center: Sun (body center) [500@10] """
r_DSB_t0 = np.array([1.556582267294774E+11, 1.349129152256939E+10, -8.638156994081538E+09])# position of Didymos System Barycenter
v_DSB_t0 = np.array([-7.322785629453647E+03, 3.319798419238497E+04, 9.918308846239352E+02]) # velocity of Didymos System Barycenter
r_Dimor_t0 = np.array([1.556582259038835E+11, 1.349129068894670E+10, -8.638156976265389E+09])
v_Dimor_t0 = np.array([-7.322906365387563E+03, 3.319810316934613E+04, 9.918029911906725E+02])

# calculate r,v,p vector of Dimorphos relative to Didymos
r_Dimor_rel = r_Dimor_t0 - r_DSB_t0
v_Dimor_rel = v_Dimor_t0 - v_DSB_t0
p_Dimor_rel = np.cross(r_Dimor_rel, v_Dimor_rel)

T11_T12_T13 = (r_Dimor_rel) / np.linalg.norm(r_Dimor_rel)
T31_T32_T33 = -p_Dimor_rel / np.linalg.norm(p_Dimor_rel)
T21_T22_T23 = np.cross(T31_T32_T33, T11_T12_T13)


# Matrix converting vector from SBC to DSB
SBC_To_DSB = np.vstack([T11_T12_T13,T21_T22_T23,T31_T32_T33])

#################################
### Ejecta Momentum Direction ###
#################################

# RA/Dec (J2000 frame) of ejecta momentum direction [deg]
# Andrew F. Cheng https://www.nature.com/articles/s41586-023-05878-z
ra  = np.deg2rad(138.0)
dec = np.deg2rad(13.0)

# Unit vector in J2000 equatorial frame
E_eq = np.array([
    np.cos(dec) * np.cos(ra),
    np.cos(dec) * np.sin(ra),
    np.sin(dec)
])

# Equatorial -> ecliptic coordinate transformation
obl = np.deg2rad(23.4392911)  # Obliquity of the ecliptic
Rx = np.array([
    [1, 0,            0           ],
    [0, np.cos(obl),  np.sin(obl) ],
    [0, -np.sin(obl), np.cos(obl) ]
])
E_ecl = Rx @ E_eq

# 'Sun Body Center' -> 'Didymos System Barycenter'
E_DSB = SBC_To_DSB @ E_ecl

# convert to Dimorphos local frame
Ry = np.array([
    [-1, 0,  0],
    [ 0, 1,  0],
    [ 0, 0, -1]
])
E_Dimorlocal = Ry @ E_DSB


###############################
### DART Incident Direction ###
###############################
# Reference frame: Sun (body center) [500@10] 2022-Sep-26 23:14:24.1830 UTC (moment of the impact)
v_DART = np.array([-3.771078059196197E+03, 2.818383818011081E+04, 9.977551366604906E+02])

v_DART_rel = v_DART - v_Dimor_t0  # velocity relative to Dimorphos
v_DART_DSB = SBC_To_DSB @ v_DART_rel
neg_DART_incident_DSB = -v_DART_DSB / np.linalg.norm(v_DART_DSB)

# convert to Dimorphos local frame
neg_DART_incident_Dimorlocal = Ry @ neg_DART_incident_DSB

