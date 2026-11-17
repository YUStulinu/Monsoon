!> Tests of the dynamical core: operator accuracy and its convergence, the
!> halo exchange, and the Jablonowski-Williamson (2006) tests: a balanced
!> steady state that must stay steady, and the baroclinic wave it seeds.
program test_dycore
  use grid
  use dynamics
  use capi, only: monsoon_on_pressure
  implicit none
  integer :: fails = 0
  real(dp) :: e24, e48

  call check_operators(24, e24)
  call check_operators(48, e48)
  print '(a, es9.2, a, es9.2, a, f5.1)', "laplacian of a degree-2 harmonic: max rel. error C24 ", e24, ", C48 ", e48, &
    ", order ", log(e24 / e48) / log(2.0_dp)
  call expect("laplacian converges at least at second order", e24 / e48 > 3.5_dp)
  call expect("laplacian error below 1e-3 at C48", e48 < 1e-3_dp)
  call jw_tests()
  if (fails > 0) then
    print '(i0, a)', fails, " failed"
    error stop 1
  end if
  print '(a)', "all dycore tests passed"

contains

  subroutine expect(what, ok)
    character(*), intent(in) :: what
    logical, intent(in) :: ok
    if (ok) then
      print '(a, a)', "  ok    ", what
    else
      print '(a, a)', "  FAIL  ", what
      fails = fails + 1
    end if
  end subroutine

  !> del^2 (x y) = -6 x y / a^2 on the sphere (x, y Cartesian coordinates of the unit vector)
  subroutine check_operators(nn, err)
    integer, intent(in) :: nn
    real(dp), intent(out) :: err
    real(dp), allocatable :: a(:, :, :), l(:, :, :)
    integer :: i, j, f
    real(dp) :: ex
    call grid_init(nn)
    allocate(a(1 - h:n + h, 1 - h:n + h, 6), l(1 - h:n + h, 1 - h:n + h, 6))
    a = 0
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          a(i, j, f) = pos(1, i, j, f) * pos(2, i, j, f)
        end do
      end do
    end do
    call exchange(a)
    ! the halo holds the field at the halo points
    err = 0
    do f = 1, 6
      do j = 1 - h, n + h
        do i = 1 - h, n + h
          err = max(err, abs(a(i, j, f) - pos(1, i, j, f) * pos(2, i, j, f)))
        end do
      end do
    end do
    if (nn == 48) then
      print '(a, es9.2)', "halo exchange, max error on x*y at C48: ", err
      call expect("halo exchange interpolates a smooth field to 1e-5", err < 1e-5_dp)
    end if
    call laplacian(a, l)
    err = 0
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          ex = -6 * pos(1, i, j, f) * pos(2, i, j, f) / a_earth**2
          err = max(err, abs(l(i, j, f) - ex))
        end do
      end do
    end do
    err = err / (6 / a_earth**2 * 0.5_dp)
  end subroutine

  !> the JW06 initial state on sigma = eta levels; perturb adds the 1 m/s bump at (20E, 40N)
  subroutine jw_init(perturb)
    logical, intent(in) :: perturb
    real(dp), parameter :: u0 = 35, eta0 = 0.252_dp, etat = 0.2_dp, t0 = 288, gam = 0.005_dp, dt_ = 4.8e5_dp
    real(dp) :: phi, eta, etav, u, tbar, tm, r, ex(3), sp, cpp, ev
    integer :: i, j, f, k
    ps = 1.0e5_dp
    do f = 1, 6
      do j = 1 - h, n + h
        do i = 1 - h, n + h
          phi = lat(i, j, f)
          sp = sin(phi)
          cpp = cos(phi)
          ev = (1 - eta0) * pi / 2
          phis(i, j, f) = u0 * cos(ev)**1.5_dp * ((-2 * sp**6 * (cpp**2 + 1.0_dp / 3) + 10.0_dp / 63) * u0 * cos(ev)**1.5_dp &
            + (1.6_dp * cpp**3 * (sp**2 + 2.0_dp / 3) - pi / 4) * a_earth * omega)
          ! the zonal unit vector
          ex = [-sin(lon(i, j, f)), cos(lon(i, j, f)), 0.0_dp]
          do k = 1, nlev
            eta = sf(k)
            etav = (eta - eta0) * pi / 2
            u = u0 * cos(etav)**1.5_dp * sin(2 * phi)**2
            if (perturb) then
              r = a_earth * acos(max(-1.0_dp, min(1.0_dp, sin(40 * pi / 180) * sp + cos(40 * pi / 180) * cpp &
                * cos(lon(i, j, f) - 20 * pi / 180))))
              u = u + exp(-(r / (a_earth / 10))**2)
            end if
            vx(i, j, f, k) = u * ex(1)
            vy(i, j, f, k) = u * ex(2)
            vz(i, j, f, k) = 0
            tbar = t0 * eta**(rd * gam / gravity)
            if (eta < etat) tbar = tbar + dt_ * (etat - eta)**5
            tm = 0.75_dp * eta * pi * u0 / rd * sin(etav) * sqrt(cos(etav)) * &
              ((-2 * sp**6 * (cpp**2 + 1.0_dp / 3) + 10.0_dp / 63) * 2 * u0 * cos(etav)**1.5_dp &
              + (1.6_dp * cpp**3 * (sp**2 + 2.0_dp / 3) - pi / 4) * a_earth * omega)
            tt(i, j, f, k) = tbar + tm
            qq(i, j, f, k) = 0
          end do
        end do
      end do
    end do
  end subroutine

  !> area-weighted rms over the sphere of the wind difference from the initial state
  real(dp) function wind_l2(x0, y0, z0)
    real(dp), intent(in) :: x0(1 - h:, 1 - h:, :, :), y0(1 - h:, 1 - h:, :, :), z0(1 - h:, 1 - h:, :, :)
    real(dp) :: s, w
    integer :: i, j, f, k
    s = 0
    w = 0
    do k = 1, nlev
      do f = 1, 6
        do j = 1, n
          do i = 1, n
            s = s + sqg(i, j, f) * ds(k) * ((vx(i, j, f, k) - x0(i, j, f, k))**2 + (vy(i, j, f, k) - y0(i, j, f, k))**2 &
              + (vz(i, j, f, k) - z0(i, j, f, k))**2)
            w = w + sqg(i, j, f) * ds(k)
          end do
        end do
      end do
    end do
    wind_l2 = sqrt(s / w)
  end function

  subroutine jw_tests()
    integer, parameter :: nl = 20, nn = 32
    real(dp) :: sig(0:nl), err5, dt, pmin, pmin_flat, t850(nn, nn, 6), z850(nn, nn, 6)
    real(dp), allocatable :: x0(:, :, :, :), y0(:, :, :, :), z0(:, :, :, :)
    integer :: k, day
    do k = 0, nl
      sig(k) = real(k, dp) / nl
    end do
    call grid_init(nn)
    call dyn_init(nl, sig)
    nu4 = 4.0e15_dp  ! as in the forecasts
    dt = 600
    ! steady state: 5 days
    call jw_init(.false.)
    allocate(x0, mold=vx); allocate(y0, mold=vy); allocate(z0, mold=vz)
    x0 = vx; y0 = vy; z0 = vz
    call dyn_run(dt, 5 * 144)
    err5 = wind_l2(x0, y0, z0)
    print '(a, f6.3, a)', "JW steady state, C32 L20, day 5: rms wind error ", err5, " m/s"
    call expect("the balanced jet stays steady (rms error < 1 m/s after 5 days)", err5 < 1.0_dp)
    pmin_flat = minval(ps(1:n, 1:n, :))
    ! baroclinic wave: 9 days
    call jw_init(.true.)
    do day = 1, 9
      call dyn_run(dt, 144)
      pmin = minval(ps(1:n, 1:n, :))
      print '(a, i0, a, f7.1, a, f6.1, a)', "  baroclinic wave day ", day, ": min ps ", pmin / 100, " hPa, max |V| ", &
        sqrt(maxval(vx(1:n, 1:n, :, :)**2 + vy(1:n, 1:n, :, :)**2 + vz(1:n, 1:n, :, :)**2)), " m/s"
    end do
    call monsoon_on_pressure(85000.0_dp, z850, t850)
    print '(a, f6.1, a, f6.1, a)', "  T850 range at day 9: ", minval(t850), " to ", maxval(t850), " K"
    call expect("the baroclinic wave deepens below 985 hPa by day 9", pmin < 98500)
    call expect("the unperturbed state stays near 1000 hPa", pmin_flat > 99000)
    call expect("no blow-up (finite, |V| < 120 m/s)", maxval(abs(vx(1:n, 1:n, :, :))) < 120 .and. pmin > 90000)
  end subroutine

end program test_dycore
