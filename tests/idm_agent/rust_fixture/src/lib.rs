pub mod shapes;

use shapes::area;
use shapes::perimeterr;
use shapes::Rectangle;

/// Return the area of a unit square.
pub fn unit_area() -> f64 {
    let rect = Rectangle {
        width: 1.0,
        height: 1.0,
    };
    area(&rect)
}

/// Return the perimeter of a unit square.
pub fn unit_perimeter() -> f64 {
    let rect = Rectangle {
        width: 1.0,
        height: 1.0,
    };
    shapes::perimeter(&rect)
}
