// SKINEX phone dermatoscope — parametric OpenSCAD model
// ------------------------------------------------------------------
// A cross-polarised, LED-lit macro attachment for a phone's main camera.
// Skin sits at the macro lens's focal plane, so the phone (focused at infinity)
// sees a sharp ~25-32 mm field with ~130-160 px/mm.
//
// Parts (choose with -D 'part="body"' etc. when exporting STL):
//   body   — light-tight cone: skin rim, colour-calibration ring, step that holds
//            the illumination polariser film + LED ring (dropped in from the top)
//   lens_cap — drops in on top of the LED ring and holds the macro lens + analyser
//            polariser film; the phone plate bolted on top locks everything in
//   plate  — phone plate with edge hook + strap slots (set it up for YOUR phone)
//   box    — electronics box for a Seeed XIAO RP2040 + push button
//   all    — everything laid out for a preview
//
// Units: mm. Print in OPAQUE BLACK PETG (blocks ambient light, survives alcohol wipes).
// Compute lens_f for your lens with: python scripts/hw_optics_table.py
// ------------------------------------------------------------------

part = "all";

/* [Optics] */
lens_f      = 25;    // macro lens focal length (mm) = 1000 / dioptres (+40 D -> 25)
lens_d      = 20.2;  // BARE lens element diameter (+0.2) — unscrew it from the clip
lens_t      = 6;     // macro lens thickness
film_t      = 0.6;   // polariser film thickness (x2 films may be stacked)

/* [Skin end] */
window_d    = 26;    // skin opening: lesions up to ~20 mm fit with margin
cal_w       = 4;     // width of the colour-calibration ring seen around the image
cal_h       = 1.5;   // height of the calibration shelf above the skin

/* [LED ring] (WS2812 12-LED ring, e.g. 37 mm OD / 23 mm ID) */
ring_od     = 37.4;
ring_id     = 22.6;
ring_t      = 3.6;   // PCB + LEDs

/* [Body] */
wall        = 2.4;
flange_d    = 58;
flange_t    = 4;
screw_r     = 24.5;    // M3 bolt circle radius (3 bolts)
m3          = 3.4;
nut_af      = 5.7;   // M3 nut across flats (+clearance)
nut_t       = 2.6;

/* [Phone plate] — measure your phone (with its case) */
phone_t     = 9.5;   // phone thickness incl. case
cam_edge    = 12;    // camera centre -> nearest long edge of the phone
cam_hole    = 15;    // >= the camera island/bump so the plate sits FLAT on the phone back
plate_w     = 60;
plate_l     = 70;
plate_t     = 2.5;

/* [Electronics box] */
box_in      = [36, 24, 14];   // XIAO 21x17.5 + button + wires

$fn = 96;

// derived heights (z = 0 is the skin)
bore_d   = ring_od - 2.4;                 // light path below the LEDs, ring rests on the step
led_z    = lens_f - lens_t / 2 - ring_t - film_t;   // underside of LED ring (lens centre at lens_f)
lens_z   = lens_f - lens_t / 2;           // bottom of the lens seat
body_h   = lens_f + lens_t / 2 + 2 * film_t + 1.2;  // top surface (lens + analyser film + lip)
body_od  = ring_od + 2 * wall;

assert(ring_id > lens_d + 1, "LED ring inner hole must clear the macro lens");
assert(window_d + 2 * cal_w <= bore_d, "calibration ring must fit inside the bore");
assert(led_z > cal_h + 8, "lens_f too short for this LED ring — use a weaker lens");
cap_z    = led_z + ring_t;                // lens_cap sits on the LED ring

module body() {
    difference() {
        union() {
            cylinder(d = body_od, h = body_h);
            translate([0, 0, body_h - flange_t]) cylinder(d = flange_d, h = flange_t);
        }
        // skin window + calibration shelf (paint/stick the colour ring on the shelf)
        translate([0, 0, -1]) cylinder(d = window_d, h = cal_h + 1.01);
        // light path from LEDs to skin
        translate([0, 0, cal_h]) cylinder(d = bore_d, h = led_z - cal_h + 0.01);
        // polariser film + LED ring (LEDs face the skin) + lens_cap, all from the top
        translate([0, 0, led_z - film_t]) cylinder(d = ring_od, h = body_h);
        // LED wires leave through a side slot — seal with black hot glue after wiring
        translate([body_od / 2 - wall - 1, -3.5, led_z]) cube([wall + 2, 7, ring_t]);
        // M3 bolts + nut traps from below the flange
        for (a = [90, 210, 330]) rotate(a) translate([screw_r, 0, 0]) {
            translate([0, 0, body_h - flange_t - 1]) cylinder(d = m3, h = flange_t + 2);
            translate([0, 0, body_h - flange_t - 0.01])
                cylinder(d = nut_af / cos(30), h = nut_t, $fn = 6);
        }
        // skin rim relief: thin cleanable lip, softer pressure on the skin
        translate([0, 0, -0.01]) difference() {
            cylinder(d = body_od + 1, h = 1.2);
            cylinder(d = window_d + 2 * cal_w + 4, h = 1.2);
        }
    }
}

module lens_cap() {
    h = body_h - cap_z;
    difference() {
        cylinder(d = ring_od - 0.4, h = h);
        // lens seat + analyser film, open to the phone
        translate([0, 0, lens_z - cap_z]) cylinder(d = lens_d, h = h);
        // the lens looks down through the LED ring
        translate([0, 0, -1]) cylinder(d = lens_d - 2, h = h + 2);
        // room for the LED ring's wires / solder pads — line this up with the body's wire slot
        translate([ring_od / 2 - 5, -3.5, -0.01]) cube([6, 7, 1.6]);
    }
}

module plate() {
    difference() {
        union() {
            // plate centred on the camera axis
            translate([-plate_w / 2, -plate_l / 2, 0]) cube([plate_w, plate_l, plate_t]);
            // hook around the phone's long edge (edge is at x = cam_edge)
            translate([cam_edge, -plate_l / 2, 0]) cube([3, plate_l, plate_t + phone_t + 2.5]);
            translate([cam_edge - 4, -plate_l / 2, plate_t + phone_t])
                cube([7, plate_l, 2.5]);
        }
        translate([0, 0, -1]) cylinder(d = cam_hole, h = plate_t + 2);
        for (a = [90, 210, 330]) rotate(a) translate([screw_r, 0, -1])
            cylinder(d = m3, h = plate_t + 2);
        // two slots for a silicone strap around the phone
        for (s = [-1, 1]) translate([-plate_w / 2 + 4, s * (plate_l / 2 - 7) - 2, -1])
            cube([plate_w / 2 + cam_edge - 10, 4, plate_t + 2]);
    }
}

module box() {
    o = box_in + [2 * wall, 2 * wall, wall];
    difference() {
        translate([-o.x / 2, -o.y / 2, 0]) cube(o);
        translate([-box_in.x / 2, -box_in.y / 2, wall]) cube(box_in + [0, 0, 1]);
        translate([o.x / 2 - wall - 1, -4.75, wall + 2]) cube([wall + 2, 9.5, 4]);    // USB-C
        translate([-o.x / 2 - 1, -3, wall + 6]) cube([wall + 2, 6, 4]);               // LED wires
        translate([0, o.y / 2 - wall - 1, wall + 7]) rotate([-90, 0, 0])
            cylinder(d = 7, h = wall + 2);                                            // button
        for (x = [-1, 1]) translate([x * (o.x / 2 - 6), 0, -1])
            cube([3, o.y + 2, 1.6], center = false);                                  // zip-tie grooves
    }
}

if (part == "body") body();
else if (part == "lens_cap") lens_cap();
else if (part == "plate") plate();
else if (part == "box") box();
else {
    body();
    translate([0, 0, cap_z + 25]) lens_cap();
    translate([0, 0, body_h + 45]) plate();
    translate([60, 0, 0]) box();
}

echo(str("SKINEX scope: lens_f=", lens_f, " mm, body height=", body_h,
         " mm, LED angle at lesion centre=", atan2((ring_od + ring_id) / 4, led_z), " deg"));
