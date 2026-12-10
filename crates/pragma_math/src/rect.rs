//! Axis-aligned 2D rectangles: `Rect` (`f32`) and `DRect` (`f64`) (DECISIONS #19, #29).
//!
//! A rectangle is `min` and `max` corners. It covers the **half-open** area `min ≤ p < max` on
//! each axis, so rectangles that share an edge never both contain a point — the rule of pixel
//! grids, UI hit tests and scissors. A rectangle is **empty** when it covers nothing:
//! `max ≤ min` on an axis, or a NaN corner.

use crate::{DVec2, Vec2};

macro_rules! rect {
    ($R:ident, $V:ident, $T:ident) => {
        impl $R {
            /// The empty rectangle at the origin.
            ///
            #[doc = ex!($R, "assert!(V::ZERO.is_empty());")]
            pub const ZERO: Self = Self { min: $V::ZERO, max: $V::ZERO };

            /// A rectangle from its corners, taken as given (an inverted one is empty).
            ///
            #[doc = ex!($R, concat!("let r = V::from_min_max(pragma_math::", stringify!($V), "::ZERO, pragma_math::", stringify!($V), "::ONE);"), "assert_eq!(r.area(), 1.0);")]
            #[inline]
            #[must_use]
            pub const fn from_min_max(min: $V, max: $V) -> Self {
                Self { min, max }
            }

            /// The rectangle spanned by two opposite corners in any order: the component-wise
            /// `min` and `max` of `a` and `b`.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_corners(", stringify!($V), "::ONE, ", stringify!($V), "::ZERO);"), concat!("assert_eq!(r, V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE));"))]
            #[inline]
            #[must_use]
            pub fn from_corners(a: $V, b: $V) -> Self {
                Self { min: a.min(b), max: a.max(b) }
            }

            /// The rectangle with corner `min` and the given `size`: `max = min + size`.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_size(", stringify!($V), "::new(10.0, 20.0), ", stringify!($V), "::new(4.0, 3.0));"), concat!("assert_eq!(r.max, ", stringify!($V), "::new(14.0, 23.0));"))]
            #[inline]
            #[must_use]
            pub fn from_min_size(min: $V, size: $V) -> Self {
                Self { min, max: min + size }
            }

            /// The rectangle with the given `center` and `size`:
            /// `min = center − size·0.5`, `max = center + size·0.5`.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_center_size(", stringify!($V), "::ZERO, ", stringify!($V), "::splat(2.0));"), concat!("assert_eq!(r.min, ", stringify!($V), "::NEG_ONE);"))]
            #[inline]
            #[must_use]
            pub fn from_center_size(center: $V, size: $V) -> Self {
                let half = size * 0.5;
                Self { min: center - half, max: center + half }
            }

            /// `max − min` (negative on an axis where the rectangle is inverted).
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_size(", stringify!($V), "::ONE, ", stringify!($V), "::new(4.0, 3.0));"), concat!("assert_eq!(r.size(), ", stringify!($V), "::new(4.0, 3.0));"))]
            #[inline]
            #[must_use]
            pub fn size(self) -> $V {
                self.max - self.min
            }

            /// `max.x − min.x`.
            ///
            #[doc = ex!($R, concat!("let r = V::from_min_size(pragma_math::", stringify!($V), "::ZERO, pragma_math::", stringify!($V), "::new(4.0, 3.0));"), "assert_eq!(r.width(), 4.0);")]
            #[inline]
            #[must_use]
            pub fn width(self) -> $T {
                self.max.x - self.min.x
            }

            /// `max.y − min.y`.
            ///
            #[doc = ex!($R, concat!("let r = V::from_min_size(pragma_math::", stringify!($V), "::ZERO, pragma_math::", stringify!($V), "::new(4.0, 3.0));"), "assert_eq!(r.height(), 3.0);")]
            #[inline]
            #[must_use]
            pub fn height(self) -> $T {
                self.max.y - self.min.y
            }

            /// `width · height`, or 0 for an empty rectangle.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("assert_eq!(V::from_min_size(", stringify!($V), "::ZERO, ", stringify!($V), "::new(4.0, 3.0)).area(), 12.0);"), concat!("assert_eq!(V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::ZERO).area(), 0.0);"))]
            #[inline]
            #[must_use]
            pub fn area(self) -> $T {
                if self.is_empty() { 0.0 } else { self.width() * self.height() }
            }

            /// The center, `(min + max) · 0.5`.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::new(4.0, 2.0));"), concat!("assert_eq!(r.center(), ", stringify!($V), "::new(2.0, 1.0));"))]
            #[inline]
            #[must_use]
            pub fn center(self) -> $V {
                (self.min + self.max) * 0.5
            }

            /// `true` if the rectangle covers nothing: `max ≤ min` on an axis, or a NaN corner.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), "assert!(V::ZERO.is_empty());", concat!("assert!(!V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE).is_empty());"))]
            #[inline]
            #[must_use]
            pub fn is_empty(self) -> bool {
                !(self.min.x < self.max.x && self.min.y < self.max.y)
            }

            /// `true` if `p` is inside: `min ≤ p < max` on both axes (half-open, so a point on
            /// a shared edge belongs to exactly one of two adjacent rectangles).
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE);"), concat!("assert!(r.contains(", stringify!($V), "::ZERO));"), concat!("assert!(!r.contains(", stringify!($V), "::ONE));"))]
            #[inline]
            #[must_use]
            pub fn contains(self, p: $V) -> bool {
                self.min.x <= p.x && p.x < self.max.x && self.min.y <= p.y && p.y < self.max.y
            }

            /// `true` if `other` lies inside `self`: every point `other` contains, `self`
            /// contains too. An empty `other` is contained in every rectangle.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let big = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::splat(4.0));"), concat!("assert!(big.contains_rect(V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::splat(4.0))));"), concat!("assert!(!big.contains_rect(V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::splat(5.0))));"))]
            #[inline]
            #[must_use]
            pub fn contains_rect(self, other: Self) -> bool {
                other.is_empty()
                    || (self.min.x <= other.min.x
                        && self.min.y <= other.min.y
                        && other.max.x <= self.max.x
                        && other.max.y <= self.max.y)
            }

            /// The overlap of two rectangles, or `None` if it is empty — also when they only
            /// touch along an edge, and whenever either rectangle is empty (DECISIONS #29).
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let a = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::splat(2.0));"), concat!("let b = V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::splat(3.0));"), concat!("assert_eq!(a.intersect(b), Some(V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::splat(2.0))));"), concat!("let c = V::from_min_max(", stringify!($V), "::splat(2.0), ", stringify!($V), "::splat(3.0));"), "assert_eq!(a.intersect(c), None);")]
            #[inline]
            #[must_use]
            pub fn intersect(self, other: Self) -> Option<Self> {
                // The emptiness of the operands is tested too: the component-wise `max`/`min`
                // ignore a NaN corner (IEEE `maxNum`/`minNum`), which would let an empty operand
                // through.
                let r = Self { min: self.min.max(other.min), max: self.max.min(other.max) };
                if self.is_empty() || other.is_empty() || r.is_empty() { None } else { Some(r) }
            }

            /// The smallest rectangle containing both. An empty rectangle contributes nothing:
            /// the union with it is the other one (and two empty ones give `other`), so
            /// accumulating dirty areas can start from [`ZERO`](Self::ZERO).
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let a = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE);"), concat!("let b = V::from_min_max(", stringify!($V), "::splat(2.0), ", stringify!($V), "::splat(3.0));"), concat!("assert_eq!(a.union(b), V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::splat(3.0)));"), "assert_eq!(V::ZERO.union(b), b);")]
            #[inline]
            #[must_use]
            pub fn union(self, other: Self) -> Self {
                let both = Self { min: self.min.min(other.min), max: self.max.max(other.max) };
                if self.is_empty() {
                    other
                } else if other.is_empty() {
                    self
                } else {
                    both
                }
            }

            /// The rectangle grown by `amount` on every side (`min − amount`, `max + amount`);
            /// a negative `amount` shrinks it and may leave it empty.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE).inflate(1.0);"), concat!("assert_eq!(r, V::from_min_max(", stringify!($V), "::NEG_ONE, ", stringify!($V), "::splat(2.0)));"), "assert!(r.inflate(-2.0).is_empty());")]
            #[inline]
            #[must_use]
            pub fn inflate(self, amount: $T) -> Self {
                Self { min: self.min - amount, max: self.max + amount }
            }

            /// The rectangle moved by `offset`.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::ONE).translate(", stringify!($V), "::X);"), "assert_eq!(r.min.x, 1.0);")]
            #[inline]
            #[must_use]
            pub fn translate(self, offset: $V) -> Self {
                Self { min: self.min + offset, max: self.max + offset }
            }

            /// The smallest rectangle with integer corners that contains `self`: `min` floored,
            /// `max` ceiled — the pixels a shape touches.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::splat(0.5), ", stringify!($V), "::splat(2.25)).round_out();"), concat!("assert_eq!(r, V::from_min_max(", stringify!($V), "::ZERO, ", stringify!($V), "::splat(3.0)));"))]
            #[inline]
            #[must_use]
            pub fn round_out(self) -> Self {
                Self { min: self.min.floor(), max: self.max.ceil() }
            }

            /// The largest rectangle with integer corners inside `self`: `min` ceiled, `max`
            /// floored — the pixels a shape covers fully. May be empty.
            ///
            #[doc = ex!($R, concat!("use pragma_math::", stringify!($V), ";"), concat!("let r = V::from_min_max(", stringify!($V), "::splat(0.5), ", stringify!($V), "::splat(2.25)).round_in();"), concat!("assert_eq!(r, V::from_min_max(", stringify!($V), "::ONE, ", stringify!($V), "::splat(2.0)));"))]
            #[inline]
            #[must_use]
            pub fn round_in(self) -> Self {
                Self { min: self.min.ceil(), max: self.max.floor() }
            }

            /// `[min.x, min.y, max.x, max.y]`.
            ///
            #[doc = ex!($R, concat!("let r = V::from_min_max(pragma_math::", stringify!($V), "::ZERO, pragma_math::", stringify!($V), "::ONE);"), "assert_eq!(r.to_array(), [0.0, 0.0, 1.0, 1.0]);")]
            #[inline]
            #[must_use]
            pub const fn to_array(self) -> [$T; 4] {
                [self.min.x, self.min.y, self.max.x, self.max.y]
            }

            /// The inverse of [`to_array`](Self::to_array).
            ///
            #[doc = ex!($R, "assert_eq!(V::from_array([0.0, 0.0, 1.0, 2.0]).height(), 2.0);")]
            #[inline]
            #[must_use]
            pub const fn from_array(a: [$T; 4]) -> Self {
                let [x0, y0, x1, y1] = a;
                Self { min: $V::new(x0, y0), max: $V::new(x1, y1) }
            }

            /// The size of the byte encoding: four scalars.
            ///
            #[doc = ex!($R, concat!("assert_eq!(V::BYTE_LEN, 4 * size_of::<", stringify!($T), ">());"))]
            pub const BYTE_LEN: usize = core::mem::size_of::<Self>();

            /// Writes [`to_array`](Self::to_array), little-endian, to the first
            /// [`BYTE_LEN`](Self::BYTE_LEN) bytes of `out` (DECISIONS #18); `None`, writing
            /// nothing, if `out` is shorter.
            ///
            #[doc = ex!($R, "let r = V::from_array([1.0, 2.0, 3.0, 4.0]);", "let mut buf = [0u8; 64];", "assert_eq!(r.write_le_bytes(&mut buf), Some(()));", "assert_eq!(V::from_le_bytes(&buf), Some(r));", "assert_eq!(r.write_le_bytes(&mut buf[..3]), None);")]
            #[inline]
            pub fn write_le_bytes(self, out: &mut [u8]) -> Option<()> {
                let out = out.get_mut(..Self::BYTE_LEN)?;
                let (lo, hi) = out.split_at_mut_checked($V::BYTE_LEN)?;
                self.min.write_le_bytes(lo)?;
                self.max.write_le_bytes(hi)
            }

            /// Reads a rectangle written by [`write_le_bytes`](Self::write_le_bytes); `None` if
            /// `bytes` is shorter than [`BYTE_LEN`](Self::BYTE_LEN).
            ///
            #[doc = ex!($R, "assert_eq!(V::from_le_bytes(&[0u8; 2]), None);", "assert_eq!(V::from_le_bytes(&[0u8; 64]), Some(V::ZERO));")]
            #[inline]
            #[must_use]
            pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
                let bytes = bytes.get(..Self::BYTE_LEN)?;
                let (lo, hi) = bytes.split_at_checked($V::BYTE_LEN)?;
                Some(Self { min: $V::from_le_bytes(lo)?, max: $V::from_le_bytes(hi)? })
            }
        }

        // `min` then `max`, no padding, the scalar's alignment (DECISIONS #23).
        const _: () = assert!(core::mem::size_of::<$R>() == 4 * core::mem::size_of::<$T>());
        const _: () = assert!(core::mem::align_of::<$R>() == core::mem::align_of::<$T>());
    };
}

/// An axis-aligned rectangle of `f32`: UI layout and clipping, scissors, window areas
/// (DECISIONS #19). 16 bytes, aligned to 4.
///
/// Covers `min ≤ p < max` on both axes; empty when `max ≤ min` on an axis or a corner is NaN.
///
/// ```
/// use pragma_math::{Rect, Vec2};
/// let button = Rect::from_min_size(Vec2::new(10.0, 10.0), Vec2::new(80.0, 24.0));
/// assert!(button.contains(Vec2::new(50.0, 20.0)));
/// let clip = Rect::from_min_max(Vec2::ZERO, Vec2::new(40.0, 600.0));
/// assert_eq!(button.intersect(clip).map(Rect::width), Some(30.0));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Rect {
    /// The minimum corner (included).
    pub min: Vec2,
    /// The maximum corner (excluded).
    pub max: Vec2,
}

/// An axis-aligned rectangle of `f64`: scroll extents and large canvases (DECISIONS #19). 32
/// bytes, aligned to 8.
///
/// ```
/// use pragma_math::{DRect, DVec2};
/// let page = DRect::from_min_size(DVec2::ZERO, DVec2::new(800.0, 1e7));
/// assert_eq!(page.center().y, 5e6);
/// assert_eq!(page.as_rect().as_drect(), page);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DRect {
    /// The minimum corner (included).
    pub min: DVec2,
    /// The maximum corner (excluded).
    pub max: DVec2,
}

rect!(Rect, Vec2, f32);
rect!(DRect, DVec2, f64);

impl Rect {
    /// To [`DRect`]: exact.
    ///
    /// ```
    /// use pragma_math::{Rect, Vec2};
    /// let r = Rect::from_min_max(Vec2::ZERO, Vec2::splat(0.1));
    /// assert_eq!(r.as_drect().max.x, f64::from(0.1f32));
    /// ```
    #[inline]
    #[must_use]
    pub fn as_drect(self) -> DRect {
        DRect {
            min: self.min.as_dvec2(),
            max: self.max.as_dvec2(),
        }
    }
}

impl DRect {
    /// To [`Rect`]: each corner rounded to the nearest `f32` (the explicit narrowing of
    /// DECISIONS #10).
    ///
    /// ```
    /// use pragma_math::{DRect, DVec2};
    /// let r = DRect::from_min_max(DVec2::ZERO, DVec2::splat(0.1));
    /// assert_eq!(r.as_rect().max.x, 0.1f32);
    /// ```
    #[inline]
    #[must_use]
    pub fn as_rect(self) -> Rect {
        Rect {
            min: self.min.as_vec2(),
            max: self.max.as_vec2(),
        }
    }
}

impl From<Rect> for DRect {
    #[inline]
    fn from(r: Rect) -> Self {
        r.as_drect()
    }
}
