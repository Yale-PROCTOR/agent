/// A rectangle defined by its width and height.
pub struct Rectangle {
    pub width: f64,
    pub height: f64,
}

/// Compute the area of a rectangle.
pub fn area(rect: &Rectangle) -> f64 {
    rect.width * rect.height
}

/// Compute the perimeter of a rectangle.
pub fn perimeter(rect: &Rectangle) -> f64 {
    2.0 * (rect.width + rect.height)
}

/// Compute the total perimeter of a collection of rectangles.
pub fn total_perimeter(rects: &Vec<Rectangle>) -> f64 {
    rects.iter().map(perimeter).sum()
}
