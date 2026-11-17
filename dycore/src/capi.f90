!> The C interface the Julia driver calls (libmonsoon). Arrays cross as
!> interior-only, column-major (i, j, face[, level]) blocks of float64.
module capi
  use iso_c_binding
  use grid
  use dynamics
  implicit none

contains

  subroutine monsoon_init(nn, nl, sigma_half, nu) bind(C, name="monsoon_init")
    integer(c_int), value :: nn, nl
    real(c_double), intent(in) :: sigma_half(0:nl)
    real(c_double), value :: nu
    call grid_init(nn)
    call dyn_init(nl, sigma_half)
    nu4 = nu
  end subroutine

  subroutine monsoon_grid(plat, plon, area) bind(C, name="monsoon_grid")
    real(c_double), intent(out) :: plat(n, n, 6), plon(n, n, 6), area(n, n, 6)
    plat = lat(1:n, 1:n, :)
    plon = lon(1:n, 1:n, :)
    area = sqg(1:n, 1:n, :) * dab * dab
  end subroutine

  subroutine monsoon_set_state(ux, uy, uz, t, q, p, zs) bind(C, name="monsoon_set_state")
    real(c_double), intent(in) :: ux(n, n, 6, nlev), uy(n, n, 6, nlev), uz(n, n, 6, nlev), t(n, n, 6, nlev), q(n, n, 6, nlev)
    real(c_double), intent(in) :: p(n, n, 6), zs(n, n, 6)
    vx(1:n, 1:n, :, :) = ux
    vy(1:n, 1:n, :, :) = uy
    vz(1:n, 1:n, :, :) = uz
    tt(1:n, 1:n, :, :) = t
    qq(1:n, 1:n, :, :) = q
    ps(1:n, 1:n, :) = p
    phis(1:n, 1:n, :) = zs
    call exchange(phis)
  end subroutine

  subroutine monsoon_get_state(ux, uy, uz, t, q, p) bind(C, name="monsoon_get_state")
    real(c_double), intent(out) :: ux(n, n, 6, nlev), uy(n, n, 6, nlev), uz(n, n, 6, nlev), t(n, n, 6, nlev), q(n, n, 6, nlev)
    real(c_double), intent(out) :: p(n, n, 6)
    ux = vx(1:n, 1:n, :, :)
    uy = vy(1:n, 1:n, :, :)
    uz = vz(1:n, 1:n, :, :)
    t = tt(1:n, 1:n, :, :)
    q = qq(1:n, 1:n, :, :)
    p = ps(1:n, 1:n, :)
  end subroutine

  subroutine monsoon_run(dt, nsteps) bind(C, name="monsoon_run")
    real(c_double), value :: dt
    integer(c_int), value :: nsteps
    call dyn_run(dt, nsteps)
  end subroutine

  !> geopotential and temperature on a pressure surface; below the ground,
  !> extrapolated with a 6.5 K/km lapse rate from the lowest level
  subroutine monsoon_on_pressure(plev, z, t) bind(C, name="monsoon_on_pressure")
    real(c_double), value :: plev
    real(c_double), intent(out) :: z(n, n, 6), t(n, n, 6)
    real(dp), allocatable :: phi(:, :, :, :)
    real(dp) :: pk(nlev), w, gam
    integer :: i, j, f, k
    gam = 0.0065_dp * rd / gravity
    allocate(phi(1 - h:n + h, 1 - h:n + h, 6, nlev))
    call geopotential(tt, ps, phi)
    do f = 1, 6
      do j = 1, n
        do i = 1, n
          pk = sf * ps(i, j, f)
          if (plev <= pk(1)) then
            z(i, j, f) = phi(i, j, f, 1) + rd * tt(i, j, f, 1) * log(pk(1) / plev)
            t(i, j, f) = tt(i, j, f, 1)
          else if (plev >= pk(nlev)) then
            t(i, j, f) = tt(i, j, f, nlev) * (plev / pk(nlev))**gam
            z(i, j, f) = phi(i, j, f, nlev) - rd * 0.5_dp * (t(i, j, f) + tt(i, j, f, nlev)) * log(plev / pk(nlev))
          else
            do k = 1, nlev - 1
              if (plev <= pk(k + 1)) exit
            end do
            k = min(k, nlev - 1)  ! NaN-safe
            w = log(plev / pk(k)) / log(pk(k + 1) / pk(k))
            z(i, j, f) = (1 - w) * phi(i, j, f, k) + w * phi(i, j, f, k + 1)
            t(i, j, f) = (1 - w) * tt(i, j, f, k) + w * tt(i, j, f, k + 1)
          end if
        end do
      end do
    end do
  end subroutine

  !> a cubed-sphere field (interior) at arbitrary latitudes/longitudes (radians)
  subroutine monsoon_remap(field, npts, plat, plon, out) bind(C, name="monsoon_remap")
    real(c_double), intent(in) :: field(n, n, 6)
    integer(c_int), value :: npts
    real(c_double), intent(in) :: plat(npts), plon(npts)
    real(c_double), intent(out) :: out(npts)
    real(dp), allocatable :: a(:, :, :)
    allocate(a(1 - h:n + h, 1 - h:n + h, 6))
    a = 0
    a(1:n, 1:n, :) = field
    call exchange(a)
    call remap(a, npts, plat, plon, out)
  end subroutine

end module capi
