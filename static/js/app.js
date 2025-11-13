function displayMovies(movies, targetElement = null) {
    const grid = targetElement || document.getElementById('moviesGrid');
    
    if (!movies || movies.length === 0) {
        grid.innerHTML = '<p class="no-results">No movies found.</p>';
        return;
    }

    grid.innerHTML = '';
    
    movies.forEach(movie => {
        const card = document.createElement('div');
        card.className = 'movie-card';
        card.onclick = () => showMovieDetails(movie.movie_id);
        
        const posterUrl = movie.poster_url || 'https://via.placeholder.com/300x450?text=No+Poster';
        const genres = movie.genres ? movie.genres.replace(/\|/g, ', ') : 'Unknown';
        
        card.innerHTML = `
            <img src="${posterUrl}" alt="${movie.title}" class="movie-poster" onerror="this.src='https://via.placeholder.com/300x450?text=No+Poster'">
            <div class="movie-info">
                <div class="movie-title">${movie.title}</div>
                <div class="movie-meta">
                    <span class="movie-rating">★ ${movie.rating || 'N/A'}</span>
                    <span class="movie-year">${movie.year || 'N/A'}</span>
                </div>
                <div class="movie-genres">${genres}</div>
            </div>
        `;
        
        grid.appendChild(card);
    });
}

function showMovieDetails(movieId) {
    fetch(`/api/movie/${movieId}`)
        .then(response => response.json())
        .then(movie => {
            const modal = document.getElementById('movieModal');
            const detailsDiv = document.getElementById('movieDetails');
            
            const posterUrl = movie.poster_url || 'https://via.placeholder.com/300x450?text=No+Poster';
            const genres = movie.genres ? movie.genres.replace(/\|/g, ', ') : 'Unknown';
            const trailerLink = movie.trailer_link || '#';
            
            detailsDiv.innerHTML = `
                <div class="movie-details">
                    <div class="movie-details-poster">
                        <img src="${posterUrl}" alt="${movie.title}" onerror="this.src='https://via.placeholder.com/300x450?text=No+Poster'">
                    </div>
                    <div class="movie-details-info">
                        <h2>${movie.title}</h2>
                        <p><span class="movie-detail-label">Rating:</span> ★ ${movie.rating || 'N/A'} / 10</p>
                        <p><span class="movie-detail-label">Year:</span> ${movie.year || 'N/A'}</p>
                        <p><span class="movie-detail-label">Genres:</span> ${genres}</p>
                        <p><span class="movie-detail-label">Director:</span> ${movie.director || 'Unknown'}</p>
                        <p><span class="movie-detail-label">Cast:</span> ${movie.cast || 'Unknown'}</p>
                        <p><span class="movie-detail-label">Description:</span></p>
                        <p>${movie.description || 'No description available.'}</p>
                        ${trailerLink !== '#' ? `<a href="${trailerLink}" target="_blank" class="btn btn-primary trailer-btn">Watch Trailer</a>` : ''}
                    </div>
                </div>
            `;
            
            modal.style.display = 'block';
        })
        .catch(error => {
            console.error('Error fetching movie details:', error);
            alert('Failed to load movie details. Please try again.');
        });
}

function closeModal() {
    const modal = document.getElementById('movieModal');
    modal.style.display = 'none';
}

window.onclick = function(event) {
    const modal = document.getElementById('movieModal');
    if (event.target === modal) {
        modal.style.display = 'none';
    }
}
