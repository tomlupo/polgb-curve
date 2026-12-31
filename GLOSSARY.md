# Glossary

**Fixing**: BondSpot's daily price and yield of each Treasury bond. Two sessions a day; the second replaces the first.

**Fixing archive**: the stored fixing pages. It knows a fixing, a day without one, a day not published yet and a wrong page apart. _Avoid_: cache, panel (the panel is the table read from it).

**Terms**: a bond's coupon and maturity. **Bond reference**: the terms of every nominal bond, from OpenFIGI or inferred from prices. A bond without terms is _unknown_ and stays out of the curve.

**Nominal bond**: fixed-coupon or zero-coupon (PS, DS, WS, OK). **Floater**: WZ (WIBOR 6M) or NZ (WIRON).

**Curve**: one day's discount curve (NSS or NS). **Curve history**: the curves of many days. _Avoid_: curves table, betas.

**Par yield**: the coupon at which a bond of that maturity costs 100; the constant-maturity yield. **Zero yield**: continuously compounded yield of a single payment.

**Floater margin**: the chained index of the floaters' mean discount margin. Its origin is arbitrary; only its changes mean anything.
