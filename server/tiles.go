package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
)

const tileSize = 256

// TileLatLon is the latitude and longitude (degrees) of pixel (px, py) of
// Web Mercator tile (z, x, y); px, py may be fractional.
func TileLatLon(z, x, y int, px, py float64) (float64, float64) {
	n := float64(int(1) << z)
	lon := (float64(x)+px/tileSize)/n*360 - 180
	m := math.Pi * (1 - 2*(float64(y)+py/tileSize)/n)
	lat := math.Atan(math.Sinh(m)) * 180 / math.Pi
	return lat, lon
}

// palettes: piecewise linear colour ramps, sampled at t in [0, 1]
var palettes = map[string][][3]float64{
	// geopotential: blues to yellows
	"viridis": {{68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}},
	// temperature and errors: blue - white - red
	"diverging": {{33, 102, 172}, {103, 169, 207}, {247, 247, 247}, {239, 138, 98}, {178, 24, 43}},
	// precipitation: transparent-ish white to deep blue
	"rain": {{250, 250, 250}, {161, 218, 180}, {65, 182, 196}, {34, 94, 168}, {37, 52, 148}},
}

func colorAt(pal string, t float64) color.RGBA {
	p, ok := palettes[pal]
	if !ok {
		p = palettes["viridis"]
	}
	if math.IsNaN(t) {
		return color.RGBA{128, 128, 128, 255}
	}
	t = math.Max(0, math.Min(1, t)) * float64(len(p)-1)
	i := int(math.Floor(t))
	if i >= len(p)-1 {
		i = len(p) - 2
	}
	w := t - float64(i)
	c := func(k int) uint8 { return uint8(math.Round((1-w)*p[i][k] + w*p[i+1][k])) }
	return color.RGBA{c(0), c(1), c(2), 255}
}

// RenderTile draws the field at lead k on tile (z, x, y), with coastlines
// (the land-sea mask's 0.5 contour) darkened when land is given.
func RenderTile(f *Field, land *Field, k, z, x, y int) []byte {
	img := image.NewRGBA(image.Rect(0, 0, tileSize, tileSize))
	span := f.Max - f.Min
	for py := 0; py < tileSize; py++ {
		for px := 0; px < tileSize; px++ {
			lat, lon := TileLatLon(z, x, y, float64(px)+0.5, float64(py)+0.5)
			c := colorAt(f.Palette, (f.Value(k, lat, lon)-f.Min)/span)
			if land != nil && coast(land, z, x, y, px, py) {
				c = color.RGBA{c.R / 3, c.G / 3, c.B / 3, 255}
			}
			img.SetRGBA(px, py, c)
		}
	}
	var buf bytes.Buffer
	png.Encode(&buf, img)
	return buf.Bytes()
}

// coast: the mask crosses 0.5 between this pixel and its right or lower neighbour
func coast(land *Field, z, x, y, px, py int) bool {
	at := func(dx, dy int) bool {
		lat, lon := TileLatLon(z, x, y, float64(px+dx)+0.5, float64(py+dy)+0.5)
		return land.Value(0, lat, lon) > 0.5
	}
	c := at(0, 0)
	return c != at(1, 0) || c != at(0, 1)
}
