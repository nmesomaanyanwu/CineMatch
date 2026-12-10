// Render helpers shared by the home page and chat page.
// All user-visible strings use textContent / attribute setters, never
// innerHTML of unescaped data.

const PLACEHOLDER_POSTER = 'https://via.placeholder.com/300x450?text=No+Poster';

function displayMovies(movies, targetElement = null) {
    const grid = targetElement || document.getElementById('moviesGrid');
    if (!grid) return;

    while (grid.firstChild) grid.removeChild(grid.firstChild);

    if (!movies || movies.length === 0) {
        const p = document.createElement('p');
        p.className = 'no-results';
        p.textContent = 'No movies found.';
        grid.appendChild(p);
        return;
    }

    movies.forEach(movie => {
        grid.appendChild(buildMovieCard(movie));
    });
}

function buildMovieCard(movie) {
    const card = document.createElement('div');
    card.className = 'movie-card';
    card.addEventListener('click', () => showMovieDetails(movie.movie_id));

    const img = document.createElement('img');
    img.className = 'movie-poster';
    img.src = movie.poster_url || PLACEHOLDER_POSTER;
    img.alt = movie.title || '';
    img.addEventListener('error', () => { img.src = PLACEHOLDER_POSTER; });
    card.appendChild(img);

    const info = document.createElement('div');
    info.className = 'movie-info';

    const title = document.createElement('div');
    title.className = 'movie-title';
    title.textContent = movie.title || 'Untitled';
    info.appendChild(title);

    const meta = document.createElement('div');
    meta.className = 'movie-meta';
    const rating = document.createElement('span');
    rating.className = 'movie-rating';
    rating.textContent = `★ ${movie.rating != null ? movie.rating : 'N/A'}`;
    const year = document.createElement('span');
    year.className = 'movie-year';
    year.textContent = movie.year != null ? String(movie.year) : 'N/A';
    meta.appendChild(rating);
    meta.appendChild(year);
    info.appendChild(meta);

    const genres = document.createElement('div');
    genres.className = 'movie-genres';
    genres.textContent = formatGenres(movie.genres);
    info.appendChild(genres);

    if (movie.reason) {
        const reason = document.createElement('div');
        reason.className = 'movie-reason';
        reason.textContent = movie.reason;
        info.appendChild(reason);
    }

    card.appendChild(info);
    return card;
}

function formatGenres(raw) {
    if (!raw) return 'Unknown';
    return String(raw).split('|').filter(Boolean).join(', ');
}

function showMovieDetails(movieId) {
    fetch(`/api/movie/${encodeURIComponent(movieId)}`)
        .then(response => response.json())
        .then(movie => {
            const modal = document.getElementById('movieModal');
            const detailsDiv = document.getElementById('movieDetails');
            if (!modal || !detailsDiv) return;
            while (detailsDiv.firstChild) detailsDiv.removeChild(detailsDiv.firstChild);
            detailsDiv.appendChild(buildMovieDetailsNode(movie));
            modal.style.display = 'block';
        })
        .catch(error => {
            console.error('Error fetching movie details:', error);
            alert('Failed to load movie details. Please try again.');
        });
}

function buildMovieDetailsNode(movie) {
    const wrap = document.createElement('div');
    wrap.className = 'movie-details';

    const posterWrap = document.createElement('div');
    posterWrap.className = 'movie-details-poster';
    const img = document.createElement('img');
    img.src = movie.poster_url || PLACEHOLDER_POSTER;
    img.alt = movie.title || '';
    img.addEventListener('error', () => { img.src = PLACEHOLDER_POSTER; });
    posterWrap.appendChild(img);
    wrap.appendChild(posterWrap);

    const info = document.createElement('div');
    info.className = 'movie-details-info';

    const h2 = document.createElement('h2');
    h2.textContent = movie.title || 'Untitled';
    info.appendChild(h2);

    info.appendChild(labelled('Rating:', `★ ${movie.rating != null ? movie.rating : 'N/A'} / 10`));
    info.appendChild(labelled('Year:', movie.year != null ? String(movie.year) : 'N/A'));
    info.appendChild(labelled('Genres:', formatGenres(movie.genres)));
    info.appendChild(labelled('Director:', movie.director || 'Unknown'));
    info.appendChild(labelled('Cast:', movie.cast || 'Unknown'));

    const descLabel = document.createElement('p');
    const descStrong = document.createElement('span');
    descStrong.className = 'movie-detail-label';
    descStrong.textContent = 'Description:';
    descLabel.appendChild(descStrong);
    info.appendChild(descLabel);

    const descBody = document.createElement('p');
    descBody.textContent = movie.description || 'No description available.';
    info.appendChild(descBody);

    const trailer = movie.trailer_link;
    if (trailer && isSafeHttpUrl(trailer)) {
        const a = document.createElement('a');
        a.href = trailer;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.className = 'btn btn-primary trailer-btn';
        a.textContent = 'Watch Trailer';
        info.appendChild(a);
    }

    wrap.appendChild(info);
    return wrap;
}

function labelled(label, value) {
    const p = document.createElement('p');
    const span = document.createElement('span');
    span.className = 'movie-detail-label';
    span.textContent = label + ' ';
    p.appendChild(span);
    p.appendChild(document.createTextNode(value));
    return p;
}

function isSafeHttpUrl(value) {
    try {
        const u = new URL(value);
        return u.protocol === 'http:' || u.protocol === 'https:';
    } catch (_err) {
        return false;
    }
}

function closeModal() {
    const modal = document.getElementById('movieModal');
    if (modal) modal.style.display = 'none';
}

window.addEventListener('click', function (event) {
    const modal = document.getElementById('movieModal');
    if (modal && event.target === modal) {
        modal.style.display = 'none';
    }
});
