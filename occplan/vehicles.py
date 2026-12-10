"""Thai vehicle classes as boxes.

Sizes are typical outer dimensions in metres (length, width, height) and axle positions are
metres from the front bumper. They are rough averages for planning, not legal limits;
edit them here or override them in the site config.
"""

VEHICLES = {
    #  name           length width height axles (from front)                      label (Thai)
    "car":         dict(l=4.6,  w=1.80, h=1.50, axles=[0.9, 3.6],                       th="รถเก๋ง"),
    "pickup":      dict(l=5.3,  w=1.85, h=1.80, axles=[0.9, 4.0],                       th="รถกระบะ"),
    "pickup_cage": dict(l=5.3,  w=1.90, h=2.60, axles=[0.9, 4.0],                       th="กระบะคอกสูง"),
    "van":         dict(l=5.4,  w=1.90, h=2.30, axles=[0.9, 4.2],                       th="รถตู้"),
    "bus":         dict(l=12.0, w=2.50, h=3.70, axles=[2.6, 8.6],                       th="รถโดยสาร"),
    "truck6":      dict(l=8.0,  w=2.50, h=3.20, axles=[1.3, 5.8],                       th="รถบรรทุก 6 ล้อ"),
    "truck10":     dict(l=10.5, w=2.50, h=3.60, axles=[1.4, 6.3, 7.6],                  th="รถบรรทุก 10 ล้อ"),
    "semi":        dict(l=16.5, w=2.50, h=4.00, axles=[1.3, 4.6, 5.9, 12.6, 13.9, 15.2], th="หัวลาก+กึ่งพ่วง"),
    "full_trailer": dict(l=19.0, w=2.50, h=3.80, axles=[1.4, 6.0, 7.3, 11.5, 17.0],     th="รถพ่วง"),
}

HEAVY = {"bus", "truck6", "truck10", "semi", "full_trailer"}

# Default mix on a Thai motorway (no motorcycles allowed). Shares, need not sum to 1.
MOTORWAY_MIX = dict(car=40, pickup=25, pickup_cage=3, van=7, bus=2, truck6=6, truck10=7, semi=7,
                    full_trailer=3)
