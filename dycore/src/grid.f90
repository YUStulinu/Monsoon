!> The equiangular gnomonic cubed sphere: N x N cells per face, cell-centred,
!> with a halo of width 2 filled by bicubic interpolation from the face that
!> owns each halo point. Vectors are stored as 3D Cartesian components, so a
!> halo exchange is the same for scalars and vectors (no rotation between faces).
module grid
  use iso_c_binding, only: c_double, c_int
  implicit none
  integer, parameter :: dp = c_double
  real(dp), parameter :: pi = acos(-1.0_dp)
  real(dp), parameter :: a_earth = 6.371229e6_dp, omega = 7.292e-5_dp, gravity = 9.80616_dp
  integer, parameter :: h = 2

  integer :: n = 0
  real(dp) :: dab
  ! face frames: centre normal and the two tangent axes
  real(dp) :: fn(3, 6), fe1(3, 6), fe2(3, 6)
  ! per point (1-h:n+h, 1-h:n+h, face): unit position, covariant and contravariant bases (scaled by a), sqrt(g)
  real(dp), allocatable :: pos(:, :, :, :), ca(:, :, :, :), cb(:, :, :, :), ka(:, :, :, :), kb(:, :, :, :)
  real(dp), allocatable :: sqg(:, :, :), fcor(:, :, :), lat(:, :, :), lon(:, :, :)
  ! halo points and their bicubic stencils in the owning face's interior
  integer :: nhalo = 0
  integer, allocatable :: hpt(:, :), own(:, :)
  real(dp), allocatable :: wts(:, :, :)

contains

  subroutine frames()
    fn = 0; fe1 = 0; fe2 = 0
    fn(:, 1) = [1, 0, 0];  fe1(:, 1) = [0, 1, 0];  fe2(:, 1) = [0, 0, 1]
    fn(:, 2) = [0, 1, 0];  fe1(:, 2) = [-1, 0, 0]; fe2(:, 2) = [0, 0, 1]
    fn(:, 3) = [-1, 0, 0]; fe1(:, 3) = [0, -1, 0]; fe2(:, 3) = [0, 0, 1]
    fn(:, 4) = [0, -1, 0]; fe1(:, 4) = [1, 0, 0];  fe2(:, 4) = [0, 0, 1]
    fn(:, 5) = [0, 0, 1];  fe1(:, 5) = [0, 1, 0];  fe2(:, 5) = [-1, 0, 0]
    fn(:, 6) = [0, 0, -1]; fe1(:, 6) = [0, 1, 0];  fe2(:, 6) = [1, 0, 0]
  end subroutine

  !> angle coordinate of cell centre i (extends past the face for halo cells)
  pure real(dp) function coord(i)
    integer, intent(in) :: i
    coord = -pi / 4 + (i - 0.5_dp) * dab
  end function

  pure function cross(u, v) result(w)
    real(dp), intent(in) :: u(3), v(3)
    real(dp) :: w(3)
    w = [u(2) * v(3) - u(3) * v(2), u(3) * v(1) - u(1) * v(3), u(1) * v(2) - u(2) * v(1)]
  end function

  !> the face that owns a unit vector, and its continuous cell indices (centre i <-> xi = i)
  subroutine locate(p, face, xi, eta)
    real(dp), intent(in) :: p(3)
    integer, intent(out) :: face
    real(dp), intent(out) :: xi, eta
    integer :: f
    real(dp) :: best, d
    best = -2
    face = 1
    do f = 1, 6
      d = dot_product(p, fn(:, f))
      if (d > best) then
        best = d
        face = f
      end if
    end do
    xi = (atan(dot_product(p, fe1(:, face)) / best) + pi / 4) / dab + 0.5_dp
    eta = (atan(dot_product(p, fe2(:, face)) / best) + pi / 4) / dab + 0.5_dp
  end subroutine

  !> cubic Lagrange weights on nodes 0..3 at t
  pure function lagrange4(t) result(w)
    real(dp), intent(in) :: t
    real(dp) :: w(4)
    w(1) = -(t - 1) * (t - 2) * (t - 3) / 6
    w(2) = t * (t - 2) * (t - 3) / 2
    w(3) = -t * (t - 1) * (t - 3) / 2
    w(4) = t * (t - 1) * (t - 2) / 6
  end function

  !> stencil origin and weights for a point at (xi, eta) of a face; lo..hi bound the usable indices
  subroutine stencil(xi, eta, lo, hi, i0, j0, w)
    real(dp), intent(in) :: xi, eta
    integer, intent(in) :: lo, hi
    integer, intent(out) :: i0, j0
    real(dp), intent(out) :: w(4, 2)
    i0 = min(max(floor(xi) - 1, lo), hi - 3)
    j0 = min(max(floor(eta) - 1, lo), hi - 3)
    w(:, 1) = lagrange4(xi - i0)
    w(:, 2) = lagrange4(eta - j0)
  end subroutine

  subroutine grid_init(nn)
    integer, intent(in) :: nn
    integer :: i, j, f, k, i0, j0, face
    real(dp) :: x, y, p(3), r, ph(3), da(3), db(3), g11, g12, g22, det, xi, eta, w(4, 2)
    n = nn
    dab = pi / (2 * n)
    call frames()
    if (allocated(pos)) deallocate(pos, ca, cb, ka, kb, sqg, fcor, lat, lon, hpt, own, wts)
    allocate(pos(3, 1 - h:n + h, 1 - h:n + h, 6), ca(3, 1 - h:n + h, 1 - h:n + h, 6), cb(3, 1 - h:n + h, 1 - h:n + h, 6))
    allocate(ka(3, 1 - h:n + h, 1 - h:n + h, 6), kb(3, 1 - h:n + h, 1 - h:n + h, 6))
    allocate(sqg(1 - h:n + h, 1 - h:n + h, 6), fcor(1 - h:n + h, 1 - h:n + h, 6))
    allocate(lat(1 - h:n + h, 1 - h:n + h, 6), lon(1 - h:n + h, 1 - h:n + h, 6))
    do f = 1, 6
      do j = 1 - h, n + h
        do i = 1 - h, n + h
          x = tan(coord(i))
          y = tan(coord(j))
          p = fn(:, f) + x * fe1(:, f) + y * fe2(:, f)
          r = norm2(p)
          ph = p / r
          ! d(P/|P|)/dx = (e1 - ph (ph . e1)) / r, dx/dalpha = 1 + x^2
          da = a_earth * (1 + x * x) * (fe1(:, f) - ph * dot_product(ph, fe1(:, f))) / r
          db = a_earth * (1 + y * y) * (fe2(:, f) - ph * dot_product(ph, fe2(:, f))) / r
          g11 = dot_product(da, da)
          g12 = dot_product(da, db)
          g22 = dot_product(db, db)
          det = g11 * g22 - g12 * g12
          pos(:, i, j, f) = ph
          ca(:, i, j, f) = da
          cb(:, i, j, f) = db
          ka(:, i, j, f) = (g22 * da - g12 * db) / det
          kb(:, i, j, f) = (-g12 * da + g11 * db) / det
          sqg(i, j, f) = sqrt(det)
          lat(i, j, f) = asin(max(-1.0_dp, min(1.0_dp, ph(3))))
          lon(i, j, f) = atan2(ph(2), ph(1))
          fcor(i, j, f) = 2 * omega * ph(3)
        end do
      end do
    end do
    ! halo points
    nhalo = 6 * ((n + 2 * h)**2 - n * n)
    allocate(hpt(3, nhalo), own(3, nhalo), wts(4, 2, nhalo))
    k = 0
    do f = 1, 6
      do j = 1 - h, n + h
        do i = 1 - h, n + h
          if (i >= 1 .and. i <= n .and. j >= 1 .and. j <= n) cycle
          k = k + 1
          call locate(pos(:, i, j, f), face, xi, eta)
          call stencil(xi, eta, 1, n, i0, j0, w)
          hpt(:, k) = [i, j, f]
          own(:, k) = [i0, j0, face]
          wts(:, :, k) = w
        end do
      end do
    end do
  end subroutine

  !> fill the halo of one field from the owning faces
  subroutine exchange(a)
    real(dp), intent(inout) :: a(1 - h:, 1 - h:, :)
    integer :: k, ii, jj
    real(dp) :: s
    do k = 1, nhalo
      s = 0
      do jj = 1, 4
        do ii = 1, 4
          s = s + wts(ii, 1, k) * wts(jj, 2, k) * a(own(1, k) + ii - 1, own(2, k) + jj - 1, own(3, k))
        end do
      end do
      a(hpt(1, k), hpt(2, k), hpt(3, k)) = s
    end do
  end subroutine

  !> fourth-order centred derivatives along the face coordinates (interior points)
  pure real(dp) function dda(a, i, j, f)
    real(dp), intent(in) :: a(1 - h:, 1 - h:, :)
    integer, intent(in) :: i, j, f
    dda = (-a(i + 2, j, f) + 8 * a(i + 1, j, f) - 8 * a(i - 1, j, f) + a(i - 2, j, f)) / (12 * dab)
  end function

  pure real(dp) function ddb(a, i, j, f)
    real(dp), intent(in) :: a(1 - h:, 1 - h:, :)
    integer, intent(in) :: i, j, f
    ddb = (-a(i, j + 2, f) + 8 * a(i, j + 1, f) - 8 * a(i, j - 1, f) + a(i, j - 2, f)) / (12 * dab)
  end function

  !> a field (with filled halo) at arbitrary points on the sphere
  subroutine remap(a, npts, plat, plon, out)
    real(dp), intent(in) :: a(1 - h:, 1 - h:, :)
    integer, intent(in) :: npts
    real(dp), intent(in) :: plat(npts), plon(npts)
    real(dp), intent(out) :: out(npts)
    integer :: m, face, i0, j0, ii, jj
    real(dp) :: p(3), xi, eta, w(4, 2)
    do m = 1, npts
      p = [cos(plat(m)) * cos(plon(m)), cos(plat(m)) * sin(plon(m)), sin(plat(m))]
      call locate(p, face, xi, eta)
      call stencil(xi, eta, 1 - h, n + h, i0, j0, w)
      out(m) = 0
      do jj = 1, 4
        do ii = 1, 4
          out(m) = out(m) + w(ii, 1) * w(jj, 2) * a(i0 + ii - 1, j0 + jj - 1, face)
        end do
      end do
    end do
  end subroutine

end module grid
